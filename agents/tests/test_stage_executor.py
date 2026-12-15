"""Unit tests for the stage-local coding executor boundary."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from langgraph.checkpoint.memory import InMemorySaver

from agents.cfu_design_agent import graph
from agents.cfu_design_agent.runtime import context_budget, failures, llm, llm_step, processes
from agents.cfu_design_agent.runtime.llm import (
    DEFAULT_MAX_TOOL_CALLS, DEFAULT_MAX_TOOL_CALLS_PER_ROUND,
    DEFAULT_MAX_TOOL_ROUNDS, LlmResult,
)
from agents.cfu_design_agent.runtime.stage_executor import (
    StageExecutionRequest,
    StageExecutor,
    _RunDirView,
)


class RunDirViewTest(unittest.TestCase):
    """Every tool result the model sees renders this run's root as {{run-dir}}."""

    def test_tool_output_is_virtualized_and_attributes_delegate(self) -> None:
        class Fake:
            rolled_back = False

            def schemas(self):
                return [{"type": "function", "function": {"name": "read_file"}}]

            def run(self, name, arguments):
                return "see agents/generated/runs/r-1/08_isa/cfu_isa.yaml"

            def rollback(self):
                self.rolled_back = True
                return "rolled back"

        inner = Fake()
        view = _RunDirView(inner, "agents/generated/runs/r-1/")
        self.assertEqual(view.schemas(), inner.schemas())
        self.assertEqual(view.run("read_file", {}), "see {{run-dir}}/08_isa/cfu_isa.yaml")
        self.assertEqual(view.rollback(), "rolled back")
        self.assertTrue(inner.rolled_back)
        # Without a run root there is nothing to hide.
        self.assertEqual(_RunDirView(inner, "").run("read_file", {}),
                         "see agents/generated/runs/r-1/08_isa/cfu_isa.yaml")


class _Session:
    def __init__(self) -> None:
        self.rolled_back = False

    def rollback(self):
        self.rolled_back = True


class _Toolset:
    latest = None

    def __init__(self, toolbox, observation_index=None, failure_index=None, **kwargs) -> None:
        self.toolbox = toolbox
        self.observation_index = observation_index
        self.failure_index = failure_index
        self.kwargs = kwargs
        self.session = _Session()
        _Toolset.latest = self

    def schemas(self):
        return [{"type": "function", "function": {"name": "read_file"}}]

    def run(self, name, arguments):
        return f"{name}:{arguments.get('path', '')}"


class _ToolClient:
    available = True
    model = "tool-client"

    def __init__(self, result=None, error=None) -> None:
        self.result = result or LlmResult("done", used_llm=True)
        self.error = error
        self.kwargs = None

    def complete_with_tools(self, system, user, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.result


class _RoundClient:
    available = True
    model = "fake-single-round"
    _stage_round_client = object()  # Never instantiates a network SDK client.

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def _chat_round(self, sdk, messages, *, allow_tools, tools, response_format):
        self.seen.append((list(messages), [item["function"]["name"] for item in tools]))
        if not self.turns:
            raise AssertionError("unexpected model request")
        turn = self.turns.pop(0)
        text, calls = turn[:2]
        reasoning_content = turn[2] if len(turn) > 2 else None
        return SimpleNamespace(
            text=text,
            reasoning=reasoning_content or "",
            reasoning_source="stream.reasoning_content" if reasoning_content is not None else "",
            finish_reason="stop",
            extra_keys=("stream", "reasoning_content") if reasoning_content is not None else (),
            input_tokens=2, output_tokens=3, total_tokens=5,
            message=SimpleNamespace(content=text, reasoning_content=reasoning_content,
                                    tool_calls=[
                SimpleNamespace(id=f"call_{len(self.seen)}_{i}", function=SimpleNamespace(
                    name=name, arguments=json.dumps(arguments)))
                for i, (name, arguments) in enumerate(calls)
            ]),
        )


class StageExecutorTest(unittest.TestCase):
    def _executor(self):
        calls = {"plain": [], "record": [], "artifacts": [], "live": []}

        def plain(*args, **kwargs):
            calls["plain"].append((args, kwargs))
            return LlmResult("plain", used_llm=True), "plain.txt"

        def record(*args, **kwargs):
            calls["record"].append((args, kwargs))
            return "raw.txt"

        def artifact(*args):
            calls["artifacts"].append(args)

        executor = StageExecutor(
            complete=plain,
            record_output=record,
            write_tool_calls=artifact,
            has_deliverable=lambda text: text == "done",
            on_tool_call=calls["live"].append,
            toolset_factory=_Toolset,
        )
        return executor, calls

    @staticmethod
    def _request(**overrides):
        values = {
            "stage": "implement_sw",
            "label": "software",
            "artifact_stage": "implementation",
            "tool_calls_relpath": "09_implementation/sw_tool_calls.yaml",
            "system": "system",
            "user": "user",
            "fallback": "fallback",
        }
        values.update(overrides)
        return StageExecutionRequest(**values)

    def test_plain_execution_delegates_to_compatible_completion(self) -> None:
        executor, calls = self._executor()
        client = object()
        output = executor.execute({}, object(), self._request(), client=client)
        self.assertEqual(output.result.text, "plain")
        self.assertEqual(output.raw_output, "plain.txt")
        self.assertEqual(output.tool_calls, ())
        args, kwargs = calls["plain"][0]
        self.assertEqual(args[:6], ({}, "implement_sw", "software", "system", "user", "fallback"))
        self.assertIs(kwargs["client"], client)

    def test_tool_execution_forwards_budget_and_records_transcript(self) -> None:
        record = {"round": 1, "name": "read_file", "arguments": {"path": "x"},
                  "result": "body", "ok": True}
        client = _ToolClient(LlmResult("done", used_llm=True, tool_calls=(record,)))
        executor, calls = self._executor()
        output = executor.execute(
            {"max_tool_rounds": 3, "max_tool_calls": 7},
            object(),
            self._request(
                tools_enabled=True,
                require_delivery=True,
                observation_index={"observations": {"x": {}}},
                response_format={"type": "json_object"},
                deliverable_hint="a delivery",
            ),
            client=client,
        )
        self.assertEqual(output.tool_calls, (record,))
        self.assertEqual(client.kwargs["max_rounds"], 3)
        self.assertEqual(client.kwargs["max_total_calls"], 7)
        self.assertEqual(client.kwargs["deliverable_hint"], "a delivery")
        self.assertTrue(client.kwargs["is_deliverable"]("done"))
        self.assertEqual(calls["record"][0][0][1:4], ("implement_sw", "software", client.result))
        self.assertEqual(calls["artifacts"][0][1:3],
                         ("implementation", "09_implementation/sw_tool_calls.yaml"))
        self.assertEqual(calls["artifacts"][0][3], [record])

    def test_tool_execution_uses_shared_defaults_when_state_omits_budgets(self) -> None:
        client = _ToolClient()
        executor, _ = self._executor()
        executor.execute({}, object(), self._request(tools_enabled=True), client=client)
        self.assertEqual(client.kwargs["max_rounds"], DEFAULT_MAX_TOOL_ROUNDS)
        self.assertEqual(client.kwargs["max_total_calls"], DEFAULT_MAX_TOOL_CALLS)
        self.assertEqual(client.kwargs["max_tool_retries"], 20)

    def test_tool_exception_audits_failure_and_returns_empty_transcript(self) -> None:
        client = _ToolClient(error=RuntimeError("unsupported"))
        executor, calls = self._executor()
        with self.assertRaisesRegex(RuntimeError, "unsupported"):
            executor.execute(
                {}, object(), self._request(tools_enabled=True), client=client
            )
        self.assertEqual(len(calls["plain"]), 0)
        self.assertTrue(_Toolset.latest.session.rolled_back)
        failure = calls["artifacts"][0][3][0]
        self.assertEqual(failure["name"], "(tool loop failed)")
        self.assertIn("unsupported", failure["arguments"]["error"])

    def test_degraded_tool_result_fails_closed_and_is_audited(self) -> None:
        result = LlmResult("done", used_llm=True, degraded_reason="no tools")
        client = _ToolClient(result)
        executor, calls = self._executor()
        with self.assertRaisesRegex(RuntimeError, "no tools"):
            executor.execute(
                {}, object(), self._request(tools_enabled=True), client=client
            )
        self.assertEqual(calls["artifacts"][0][3][0]["name"], "(tools unavailable)")
        self.assertTrue(_Toolset.latest.session.rolled_back)

    def test_record_failure_rolls_back_before_propagating(self) -> None:
        executor, _calls = self._executor()
        executor._record_output = mock.Mock(side_effect=OSError("artifact failed"))
        with self.assertRaises(OSError):
            executor.execute(
                {}, object(), self._request(tools_enabled=True),
                client=_ToolClient(LlmResult("done", used_llm=True)),
            )
        self.assertTrue(_Toolset.latest.session.rolled_back)

    def test_implement_structured_submit_retries_before_companion_effects(self) -> None:
        class SchemaClient(_RoundClient):
            def _chat_round(self, sdk, messages, *, allow_tools, tools, response_format):
                self.schemas = tools
                return super()._chat_round(sdk, messages, allow_tools=allow_tools,
                                           tools=tools, response_format=response_format)

        client = SchemaClient([
            ("", [("submit_stage", {"delivery": "done", "design_type": "draft", "unimplemented": []}),
                  ("read_file", {"path": "must-not-run"})]),
            ("", [("submit_stage", {"delivery": "done", "design_type": "complete", "unimplemented": ["unfinished"]}),
                  ("read_file", {"path": "must-not-run"})]),
            ("", [("submit_stage", {"delivery": "done", "design_type": "complete", "unknown": True}),
                  ("read_file", {"path": "must-not-run"})]),
            ("", [("submit_stage", {"delivery": "done", "design_type": "draft", "unimplemented": ["finish ALU"]})]),
        ])
        executor, calls = self._executor()
        gate = mock.Mock(return_value=True)
        output = executor.execute({}, object(), self._request(stage="implement", tools_enabled=True,
                                  native_tool_loop=True, submit_stage=gate), client=client)
        self.assertEqual(output.result.accepted_submit,
                         {"delivery": "done", "design_type": "draft",
                          "unimplemented": ["finish ALU"], "unverified": []})
        self.assertEqual(gate.call_count, 1)
        self.assertEqual(len([e for e in calls["live"] if e["name"] == "read_file"
                              and e["result"].startswith("skipped:")]), 3)
        params = client.schemas[-1]["function"]["parameters"]
        self.assertIn("design_type", params["required"])
        self.assertNotIn("unimplemented", params["required"])
        converted = llm._responses_tools(client.schemas)
        submit_schema = next(tool for tool in converted if tool["name"] == "submit_stage")
        self.assertEqual(submit_schema["parameters"], params)

    def test_complete_submit_may_declare_unrun_verification_only(self) -> None:
        client = _RoundClient([
            ("", [("submit_stage", {"delivery": "done", "design_type": "complete",
                                    "unverified": ["simulation and synthesis not run"]})]),
        ])
        executor, _calls = self._executor()
        output = executor.execute({}, object(), self._request(stage="implement", tools_enabled=True,
                                  native_tool_loop=True, submit_stage=mock.Mock(return_value=True)),
                                  client=client)
        self.assertEqual(output.result.accepted_submit["design_type"], "complete")
        self.assertEqual(output.result.accepted_submit["unimplemented"], [])
        self.assertEqual(output.result.accepted_submit["unverified"],
                         ["simulation and synthesis not run"])

    def test_implement_submit_parameter_validation(self) -> None:
        from agents.cfu_design_agent.runtime.stage_executor import implementation_submit_error
        for args in ({}, {"design_type": "bogus"}, {"design_type": "draft"},
                     {"design_type": "draft", "unimplemented": [""]},
                     {"design_type": "complete", "unimplemented": "none"},
                     {"design_type": "complete", "unimplemented": ["unfinished"]},
                     {"design_type": "complete", "unimplemented": [1]},
                     {"design_type": "complete", "unverified": "none"},
                     {"design_type": "complete", "unverified": [""]},
                     {"design_type": "complete", "unverified": [1]},
                     {"design_type": "complete", "extra": True},
                     {"design_type": ["complete"]}):
            with self.subTest(args=args):
                self.assertTrue(implementation_submit_error(args))
        for args in ({"design_type": "complete"}, {"design_type": "complete", "unimplemented": []},
                     {"design_type": "complete", "unverified": ["simulation not run"]},
                     {"design_type": "draft", "unimplemented": ["unfinished"]},
                     {"design_type": "draft", "unimplemented": ["unfinished"],
                      "unverified": ["synthesis not run"]}):
            self.assertEqual(implementation_submit_error(args), "")

    def test_native_graph_interleaves_tools_and_gates_explicit_submission(self) -> None:
        client = _RoundClient([
            ("", [("read_file", {"path": "one"})]),
            ("", [("read_file", {"path": "two"})]),
            ("", [("submit_stage", {"delivery": "done"})]),
        ])
        executor, calls = self._executor()
        submitted = []
        saver = InMemorySaver()
        output = executor.execute(
            {"max_tool_rounds": 2, "max_tool_calls": 2}, object(),
            self._request(tools_enabled=True, native_tool_loop=True,
                          submit_stage=lambda delivery: submitted.append(delivery) or True,
                          stage_checkpointer=saver, stage_thread_id="test-stage-native-unique-1"),
            client=client,
        )
        self.assertEqual(submitted, ["done"])
        self.assertEqual(output.result.text, "done")
        self.assertEqual(output.result.tool_rounds, 2)
        self.assertEqual([c["arguments"]["path"] for c in output.tool_calls[:-1]], ["one", "two"])
        self.assertEqual([c["name"] for c in calls["live"]], ["read_file", "read_file", "submit_stage"])
        self.assertTrue(output.tool_calls[-1]["ok"])
        self.assertEqual(client.seen[-1][1], ["submit_stage"])
        self.assertEqual(saver.get_tuple({"configurable": {
            "thread_id": "test-stage-native-unique-1"}}).checkpoint["channel_values"]["total_calls"], 2)

    def test_native_graph_reasks_a_round_the_provider_cut_off(self) -> None:
        class CutOffClient(_RoundClient):
            def __init__(self, turns, cut_offs, reason="max_output_tokens"):
                super().__init__(turns)
                self.cut_offs = cut_offs
                self.reason = reason
                self.payloads = []

            def _chat_round(self, sdk, messages, *, allow_tools, tools, response_format):
                self.payloads.append(list(messages))
                if self.cut_offs > 0:
                    self.cut_offs -= 1
                    raise llm.IncompleteResponseError(
                        self.reason,
                        {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3})
                return super()._chat_round(sdk, messages, allow_tools=allow_tools,
                                           tools=tools, response_format=response_format)

        client = CutOffClient([("", [("submit_stage", {"delivery": "done",
                                                      "design_type": "complete"})])], 2)
        executor, _calls = self._executor()
        output = executor.execute(
            {}, object(),
            self._request(stage="implement", tools_enabled=True, native_tool_loop=True,
                          submit_stage=mock.Mock(return_value=True)),
            client=client,
        )
        # The stage completes instead of dying on a provider cut-off, and the
        # partial reply was never executed: only the submit ran.
        self.assertIsNotNone(output.result.accepted_submit)
        self.assertEqual(len(client.payloads), 3)
        self.assertEqual(client.payloads[0], client.payloads[1])
        nudges = [m for m in client.payloads[2]
                  if m.get("content") == llm.LLM_ROUND_RECOVERY_NUDGE]
        self.assertEqual(len(nudges), 1)
        self.assertEqual([c["name"] for c in output.tool_calls], ["submit_stage"])

    def test_native_graph_does_not_reask_a_provider_refusal(self) -> None:
        class RefusingClient(_RoundClient):
            def __init__(self, turns):
                super().__init__(turns)
                self.payloads = []

            def _chat_round(self, sdk, messages, *, allow_tools, tools, response_format):
                self.payloads.append(list(messages))
                raise llm.IncompleteResponseError("content_filter", None)

        client = RefusingClient([("", [("submit_stage", {"delivery": "done",
                                                       "design_type": "complete"})])])
        executor, _calls = self._executor()
        with self.assertRaises(llm.IncompleteResponseError):
            executor.execute(
                {}, object(),
                self._request(tools_enabled=True, native_tool_loop=True,
                              submit_stage=mock.Mock(return_value=True)),
                client=client,
            )
        self.assertEqual(len(client.payloads), 1)

    def test_native_graph_echoes_provider_reasoning_on_followup_tool_turn(self) -> None:
        reasoning = "  provider reasoning must round-trip exactly \n"
        client = _RoundClient([
            ("", [("read_file", {"path": "one"})], reasoning),
            ("", [("submit_stage", {"delivery": "done"})]),
        ])
        executor, _ = self._executor()
        output = executor.execute(
            {"max_tool_rounds": 1}, object(),
            self._request(tools_enabled=True, native_tool_loop=True,
                          submit_stage=lambda _delivery: True), client=client,
        )
        assistant_turn = next(item for item in client.seen[1][0]
                              if item.get("role") == "assistant")
        self.assertEqual(assistant_turn["reasoning_content"], reasoning)
        self.assertEqual(output.result.text, "done")

    def test_native_graph_default_accepts_four_calls_in_one_round(self) -> None:
        client = _RoundClient([
            ("", [("read_file", {"path": str(i)})
                   for i in range(DEFAULT_MAX_TOOL_CALLS_PER_ROUND)]),
            ("", [("submit_stage", {"delivery": "done"})]),
        ])
        executor, _ = self._executor()
        output = executor.execute(
            {}, object(),
            self._request(tools_enabled=True, native_tool_loop=True,
                          submit_stage=lambda _delivery: True), client=client,
        )
        self.assertEqual(len(output.tool_calls), DEFAULT_MAX_TOOL_CALLS_PER_ROUND + 1)
        self.assertTrue(all(call["ok"] for call in output.tool_calls))
        self.assertEqual(output.result.tool_rounds, 1)

    def test_native_graph_default_skips_calls_beyond_four(self) -> None:
        client = _RoundClient([
            ("", [("read_file", {"path": str(i)}) for i in range(6)]),
            ("", [("submit_stage", {"delivery": "done"})]),
        ])
        executor, _ = self._executor()
        output = executor.execute(
            {}, object(), self._request(tools_enabled=True, native_tool_loop=True,
                                        submit_stage=lambda _delivery: True), client=client,
        )
        self.assertEqual([c["ok"] for c in output.tool_calls[:6]],
                         [True, True, True, True, False, False])
        self.assertTrue(all(c["result"].startswith("skipped:") for c in output.tool_calls[4:6]))

    def test_native_graph_rejects_unoffered_and_over_budget_calls(self) -> None:
        client = _RoundClient([
            ("", [("edit_hardware", {}), ("read_file", {"path": "one"}),
                   ("read_file", {"path": "two"})]),
            ("", [("submit_stage", {"delivery": "done"})]),
        ])
        executor, calls = self._executor()
        output = executor.execute(
            {"max_tool_rounds": 1, "max_tool_calls": 1}, object(),
            self._request(tools_enabled=True, native_tool_loop=True,
                          submit_stage=lambda _delivery: True), client=client,
        )
        self.assertEqual([c["ok"] for c in output.tool_calls], [False, True, False, True])
        self.assertIn("denied by access policy", output.tool_calls[0]["result"])
        self.assertIn("budget", output.tool_calls[2]["result"])
        self.assertEqual(len(calls["artifacts"]), 1)
        self.assertIn("read_file", client.seen[-1][1])

    def test_native_graph_records_a_tool_usage_error_as_failed(self) -> None:
        # Observed 2026-09-29: every "usage error:" was journaled as ok=True, so
        # the transcript of a stage that spent its whole budget on bad calls
        # looked like a stage that had answered.
        client = _RoundClient([
            ("", [("read_file", {"path": "nope"})]),
            ("", [("submit_stage", {"delivery": "done"})]),
        ])
        executor, _ = self._executor()
        with mock.patch.object(_Toolset, "run",
                               return_value="usage error: no such file: nope"):
            output = executor.execute(
                {}, object(),
                self._request(tools_enabled=True, native_tool_loop=True,
                              submit_stage=lambda _delivery: True), client=client,
            )
        self.assertEqual([c["ok"] for c in output.tool_calls], [False, True])
        self.assertIn("usage error", output.tool_calls[0]["result"])

    def test_a_rejection_can_still_be_fixed_after_the_tool_budget_is_spent(self) -> None:
        # The gate demands an applied change, so a corrective round that could
        # only resubmit would be useless: the tools come back for it.
        client = _RoundClient([
            ("", [("read_file", {"path": "one"})]),
            ("", [("submit_stage", {"delivery": "described, not applied"})]),
            ("", [("read_file", {"path": "two"})]),
            ("", [("submit_stage", {"delivery": "applied"})]),
        ])
        executor, _ = self._executor()
        answers = [True]

        def gate(delivery: str):
            if answers:
                answers.pop()
                return False, "no hardware target was edited"
            return True, ""

        output = executor.execute(
            # One tool round: the first round is the whole exploration budget.
            {"max_tool_rounds": 1, "max_tool_calls": 1}, object(),
            self._request(tools_enabled=True, native_tool_loop=True, submit_stage=gate),
            client=client,
        )
        self.assertEqual(output.result.text, "applied")
        self.assertFalse(output.tool_calls[1]["ok"])
        # The corrective call ran instead of being skipped for budget.
        self.assertTrue(output.tool_calls[2]["ok"], output.tool_calls[2])
        self.assertEqual(output.tool_calls[2]["result"], "read_file:two")

    def test_a_submission_batched_with_other_calls_is_not_fatal(self) -> None:
        # Observed 2026-09-30 (crc32-run-0002): the model asked for one more
        # read in the same turn as `submit_stage`, and the stage died with
        # "submit_stage must be the sole tool call" before the gate ran.
        client = _RoundClient([
            ("", [("read_file", {"path": "one"}), ("submit_stage", {"delivery": "described"})]),
            ("", [("read_file", {"path": "two"})]),
            ("", [("submit_stage", {"delivery": "fixed"})]),
        ])
        executor, _ = self._executor()
        answers = [True]

        def gate(delivery: str):
            if answers:
                answers.pop()
                return False, "no hardware target was edited"
            return True, ""

        output = executor.execute(
            {}, object(),
            self._request(tools_enabled=True, native_tool_loop=True, submit_stage=gate),
            client=client,
        )
        self.assertEqual(output.result.text, "fixed")
        self.assertEqual([c["name"] for c in output.tool_calls],
                         ["read_file", "submit_stage", "read_file", "submit_stage"])
        # The batched read ran, and the gate's reason reached the model.
        self.assertTrue(output.tool_calls[0]["ok"])
        self.assertFalse(output.tool_calls[1]["ok"])
        follow_up = " ".join(str(item.get("content", "")) for item in client.seen[1][0])
        self.assertIn("no hardware target was edited", follow_up)

    def test_malformed_submissions_get_feedback_before_a_corrected_submit(self):
        for calls in ([('submit_stage', {'delivery': 'one'}), ('submit_stage', {'delivery': 'two'})],
                      [('submit_stage', {})]):
            with self.subTest(calls=calls):
                executor, _ = self._executor()
                gate = mock.Mock(return_value=True)
                client = _RoundClient([('', calls), ('', [('submit_stage', {'delivery': 'done'})])])
                output = executor.execute({}, object(), self._request(tools_enabled=True,
                    native_tool_loop=True, submit_stage=gate), client=client)
                self.assertEqual(output.result.text, 'done')
                gate.assert_called_once_with('done')
                self.assertIn('Total tool retries used: 1/20', str(client.seen[1][0]))
                context_budget._tool_batches(client.seen[1][0])
                llm._responses_items(client.seen[1][0])

    def test_malformed_calls_never_pollute_wire_history_or_execute(self):
        for name, arguments in (('', {}), ('read_file', [])):
            with self.subTest(name=name, arguments=arguments):
                executor, _ = self._executor()
                client = _RoundClient([
                    ('', [(name, arguments), ('read_file', {'path': 'valid'})]),
                    ('', [('submit_stage', {'delivery': 'done'})]),
                ])
                with mock.patch.object(_Toolset, 'run', return_value='body') as run:
                    output = executor.execute({}, object(), self._request(tools_enabled=True,
                        native_tool_loop=True, submit_stage=lambda _: True), client=client)
                run.assert_called_once_with('read_file', {'path': 'valid'})
                self.assertFalse(output.tool_calls[0]['ok'])
                context_budget._tool_batches(client.seen[1][0])
                items = llm._responses_items(client.seen[1][0])
                wire_calls = [item for item in items if item.get('type') == 'function_call']
                self.assertEqual(len(wire_calls), 1)
                self.assertIn('malformed tool call', str(client.seen[1][0]))

    def test_rejected_edits_and_diagnoses_reopen_last_round_for_correction(self):
        for error in ('edit rejected: SEARCH did not match', 'diagnosis rejected: wrong failure id',
                      'repair route rejected: unsupported route'):
            with self.subTest(error=error):
                executor, _ = self._executor()
                client = _RoundClient([
                    ('', [('read_file', {})]), ('', [('read_file', {})]),
                    ('', [('submit_stage', {'delivery': 'done'})]),
                ])
                with mock.patch.object(_Toolset, 'run', side_effect=[error, 'body']):
                    output = executor.execute({'max_tool_rounds': 1}, object(),
                        self._request(tools_enabled=True, native_tool_loop=True,
                                      submit_stage=lambda _: True), client=client)
                self.assertFalse(output.tool_calls[0]['ok'])
                self.assertIn('Total tool retries used: 1/20', str(client.seen[1][0]))
                self.assertIn('read_file', client.seen[1][1])

    def test_default_ten_retries_can_recover_even_after_exploration_budget(self):
        executor, _ = self._executor()
        turns = [('', [('read_file', {'path': 'x'})])] * 21
        client = _RoundClient(turns + [('', [('submit_stage', {'delivery': 'done'})])])
        with mock.patch.object(_Toolset, 'run', side_effect=[ValueError('bad path')] * 20 + ['body']):
            output = executor.execute({'max_tool_rounds': 1, 'max_tool_calls': 1}, object(),
                self._request(tools_enabled=True, native_tool_loop=True,
                              submit_stage=lambda _: True), client=client)
        self.assertEqual(output.result.text, 'done')
        self.assertEqual(sum(not c['ok'] for c in output.tool_calls), 20)
        self.assertIn('20/20', str(client.seen[-2][0]))
        self.assertFalse(_Toolset.latest.session.rolled_back)

    def test_retries_are_shared_and_success_does_not_reset_them(self):
        executor, calls = self._executor()
        client = _RoundClient([
            ('', [('read_file', {})]), ('', [('read_file', {})]),
            ('', [('submit_stage', {'delivery': 'bad'})]), ('', [('read_file', {})]),
        ])
        with mock.patch.object(_Toolset, 'run', side_effect=['usage error: bad', 'body', ValueError('bad')]):
            with self.assertRaises(failures.StageDeliveryFailure) as caught:
                executor.execute({'max_tool_retries': 2}, object(),
                    self._request(tools_enabled=True, native_tool_loop=True,
                                  submit_stage=lambda _: False), client=client)
        self.assertEqual(caught.exception.terminal_reason, 'tool_retries_exhausted')
        self.assertEqual(len(caught.exception.tool_calls), 4)
        self.assertEqual(len(calls['live']), 4)
        self.assertTrue(_Toolset.latest.session.rolled_back)

    def test_default_retry_exhaustion_audits_the_eleventh_failure(self):
        executor, calls = self._executor()
        client = _RoundClient([('', [('submit_stage', {'delivery': 'bad'})])] * 21)
        with self.assertRaises(failures.StageDeliveryFailure) as caught:
            executor.execute({}, object(), self._request(tools_enabled=True,
                native_tool_loop=True, submit_stage=lambda _: False), client=client)
        self.assertEqual(caught.exception.terminal_reason, 'tool_retries_exhausted')
        self.assertEqual(len(calls['live']), 21)
        self.assertEqual(len(caught.exception.tool_calls), 21)
        self.assertIn('20/20', calls['live'][-1]['result'])
        self.assertTrue(_Toolset.latest.session.rolled_back)

    def test_cancelled_tool_is_not_retried(self):
        executor, _ = self._executor()
        client = _RoundClient([('', [('read_file', {})])])
        with mock.patch.object(_Toolset, 'run', side_effect=processes.ValidationCancelled('cancelled')):
            with self.assertRaises(processes.ValidationCancelled):
                executor.execute({}, object(), self._request(tools_enabled=True,
                    native_tool_loop=True, submit_stage=lambda _: True), client=client)
        self.assertEqual(len(client.seen), 1)
        self.assertTrue(_Toolset.latest.session.rolled_back)

    def test_the_last_tool_round_is_announced_while_tools_remain(self) -> None:
        # Observed 2026-09-30: the only budget message told the model to "submit
        # now" after the tools were gone, so a stage that read every round
        # submitted work it had never applied.
        client = _RoundClient([
            ("", [("read_file", {"path": "one"})]),
            ("", [("read_file", {"path": "two"})]),
            ("", [("submit_stage", {"delivery": "done"})]),
        ])
        executor, _ = self._executor()
        executor.execute(
            {"max_tool_rounds": 2}, object(),
            self._request(tools_enabled=True, native_tool_loop=True,
                          submit_stage=lambda _delivery: True), client=client,
        )
        first = " ".join(str(item.get("content", "")) for item in client.seen[0][0])
        second = " ".join(str(item.get("content", "")) for item in client.seen[1][0])
        self.assertNotIn("last tool round", first)
        self.assertIn("This is your last tool round", second)
        self.assertIn("only submit_stage is available", second)

    def test_the_corrective_round_fits_inside_the_turn_ceiling(self) -> None:
        # A rejected delivery gets bounded repair turns, then a submit-only
        # finalization turn rather than an open-ended correction mode.
        client = _RoundClient([
            ("", [("read_file", {"path": "one"})]),
            ("", [("submit_stage", {"delivery": "not applied"})]),
            ("", [("read_file", {"path": "two"})]),
            ("", [("read_file", {"path": "three"})]),
            ("", [("read_file", {"path": "four"})]),
            ("", [("read_file", {"path": "five"})]),
            ("", [("submit_stage", {"delivery": "applied"})]),
        ])
        executor, _ = self._executor()
        answers = [True]

        def gate(delivery: str):
            if answers:
                answers.pop()
                return False, "no hardware target was edited"
            return True, ""

        output = executor.execute(
            {"max_tool_rounds": 1}, object(),
            self._request(tools_enabled=True, native_tool_loop=True, submit_stage=gate),
            client=client,
        )
        self.assertEqual(output.result.text, "applied")
        self.assertEqual(client.seen[-1][1], ["submit_stage"])
        self.assertIn("Finalize this stage now", " ".join(
            str(item.get("content", "")) for item in client.seen[-1][0]))

    def test_finalize_only_retries_a_prose_response_with_submit_stage(self) -> None:
        client = _RoundClient([
            ("", [("read_file", {"path": "one"})]),
            ("I am done and will submit", []),
            ("", [("submit_stage", {"delivery": "done"})]),
        ])
        executor, _ = self._executor()
        output = executor.execute(
            {"max_tool_rounds": 1}, object(),
            self._request(tools_enabled=True, native_tool_loop=True,
                          submit_stage=lambda _delivery: True),
            client=client,
        )
        self.assertEqual(output.result.text, "done")
        self.assertEqual(client.seen[1][1], ["submit_stage"])
        self.assertEqual(client.seen[2][1], ["submit_stage"])
        follow_up = " ".join(str(item.get("content", "")) for item in client.seen[2][0])
        self.assertIn("Only submit_stage is available", follow_up)

    def test_native_graph_rejects_checkpoint_thread_reuse(self) -> None:
        saver = InMemorySaver()
        executor, _ = self._executor()
        request = self._request(tools_enabled=True, native_tool_loop=True,
                                submit_stage=lambda _delivery: True,
                                stage_checkpointer=saver,
                                stage_thread_id="test-stage-native-unique-2")
        executor.execute({}, object(), request, client=_RoundClient([
            ("", [("submit_stage", {"delivery": "done"})])]))
        with self.assertRaisesRegex(ValueError, "resume is not safe"):
            executor.execute({}, object(), request, client=_RoundClient([]))

    def test_native_graph_without_submission_fails_and_rolls_back(self) -> None:
        client = _RoundClient([("just prose", []), ("still prose", []), ("again", [])])
        executor, calls = self._executor()
        with self.assertRaisesRegex(RuntimeError, "did not call submit_stage"):
            executor.execute(
                {"max_tool_rounds": 1}, object(),
                self._request(tools_enabled=True, native_tool_loop=True,
                              submit_stage=lambda _delivery: True), client=client,
            )
        self.assertTrue(_Toolset.latest.session.rolled_back)
        self.assertEqual(calls["artifacts"][-1][3][0]["name"], "(tool loop failed)")

    def test_native_graph_rejected_gate_fails_and_rolls_back(self) -> None:
        # A rejection is correctable once (the reason goes back to the model), so
        # the stage only fails after the retry is rejected too.
        client = _RoundClient([("", [("submit_stage", {"delivery": "done"})]),
                               ("", [("submit_stage", {"delivery": "done again"})])])
        executor, _ = self._executor()
        with self.assertRaisesRegex(RuntimeError, "gate rejected"):
            executor.execute(
                {"max_tool_retries": 1}, object(), self._request(tools_enabled=True, native_tool_loop=True,
                                             submit_stage=lambda _delivery: False), client=client,
            )
        self.assertTrue(_Toolset.latest.session.rolled_back)
        self.assertEqual(_["artifacts"][-1][3][0]["name"], "submit_stage")
        self.assertFalse(_["artifacts"][-1][3][0]["ok"])

    def test_native_graph_rejection_reason_is_fed_back_and_can_be_fixed(self) -> None:
        # Observed 2026-09-29: a delivery that named no applied edit was rejected
        # with a bare message and the whole run died with it. The model now gets
        # the gate's reason and one chance to fix the work.
        client = _RoundClient([("", [("submit_stage", {"delivery": "nothing applied"})]),
                               ("", [("edit_hardware", {"edits": []})]),
                               ("", [("submit_stage", {"delivery": "applied now"})])])
        executor, _ = self._executor()
        answers = ["no hardware target was edited", True]
        reasons: list[str] = []

        def gate(delivery: str):
            answer = answers.pop(0)
            reasons.append(delivery)
            return (answer, "") if answer is True else (False, answer)

        output = executor.execute(
            {}, object(), self._request(tools_enabled=True, native_tool_loop=True,
                                        submit_stage=gate), client=client,
        )
        self.assertEqual(output.result.text, "applied now")
        self.assertEqual(reasons, ["nothing applied", "applied now"])
        rejected = output.tool_calls[0]
        self.assertFalse(rejected["ok"])
        self.assertIn("no hardware target was edited", rejected["result"])
        # The reason reached the model before it tried again.
        follow_up = " ".join(str(item.get("content", "")) for item in client.seen[1][0])
        self.assertIn("no hardware target was edited", follow_up)
        self.assertTrue(output.tool_calls[-1]["ok"])

    def test_native_graph_requires_external_gate(self) -> None:
        executor, _ = self._executor()
        with self.assertRaisesRegex(ValueError, "independent submit_stage gate"):
            executor.execute({}, object(), self._request(tools_enabled=True,
                native_tool_loop=True), client=_RoundClient([]))

    def test_graph_wrapper_uses_late_bound_complete_patch(self) -> None:
        client = mock.Mock(available=False)
        expected = LlmResult("patched", used_llm=True)
        with mock.patch.object(llm_step, "_complete_llm", return_value=(expected, "patched.txt")) as complete:
            result, raw, calls = llm_step._run_agent_step(
                {"agent_tools": True},
                object(),
                stage="implement_sw",
                label="software",
                artifact_stage="implementation",
                tool_calls_relpath="09_implementation/sw_tool_calls.yaml",
                system="system",
                user="user",
                fallback="fallback",
                client=client,
            )
        self.assertIs(result, expected)
        self.assertEqual(raw, "patched.txt")
        self.assertEqual(calls, [])
        complete.assert_called_once()


if __name__ == "__main__":
    unittest.main()
