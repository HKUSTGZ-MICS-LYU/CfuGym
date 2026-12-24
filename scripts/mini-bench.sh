gcp python3 -m cfubench benchmark --preset mini \
  --llm-config muse-ember --opencode-bin opencode --jobs 2

gcp python3 -m cfubench benchmark --preset mini \
  --llm-config deepseek-flash --opencode-bin opencode --jobs 2 --cost-backend vivado