sg docker -c '/home/jzj/miniconda3/envs/mico_env/bin/python -m cfubench benchmark \
  --preset mini \
  --llm-config deepseek-flash \
  --opencode-bin /home/jzj/.opencode/bin/opencode \
  --jobs 2'

sg docker -c '/home/jzj/miniconda3/envs/mico_env/bin/python -m cfubench benchmark \
  --preset mini \
  --llm-config deepseek-flash-1017 \
  --opencode-bin /home/jzj/.opencode/bin/opencode \
  --jobs 2'

sg docker -c '/home/jzj/miniconda3/envs/mico_env/bin/python -m cfubench benchmark \
  --preset mini \
  --llm-config glm-5.3-flash \
  --opencode-bin /home/jzj/.opencode/bin/opencode \
  --jobs 2'

sg docker -c '/home/jzj/miniconda3/envs/mico_env/bin/python -m cfubench benchmark \
  --preset mini \
  --llm-config qwen4-35b \
  --opencode-bin /home/jzj/.opencode/bin/opencode \
  --jobs 2'