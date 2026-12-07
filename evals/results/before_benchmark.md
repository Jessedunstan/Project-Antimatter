# Project Antimatter — Autonomous Bug-Repair Benchmark Report

## 1. Aggregate Model Scoreboard

| Model | Tasks Passed | Pass Rate | Avg Steps | Total Tool Calls | Tool Call Errors | Avg Wall Time (s) | Total Time (s) | Prompt Tok | Gen Tok | Model Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5-coder:7b` | **10 / 10** | **100.0%** | 5.00 | 57 | 0 | 10.33s | 103.3s | 64332 | 2222 | 50 |
| `llama3.2:1b` | **1 / 10** | **10.0%** | 4.40 | 52 | 24 | 7.25s | 72.5s | 43042 | 8022 | 44 |

## 2. Per-Task Breakdown

| Task ID | Bug Description | Model | Result | Steps | Tool Calls | Tool Errors | Time (s) | Prompt Tok | Gen Tok | Tools Used |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `01_pagination_offset` | Off-by-one pagination slice calculation | `qwen2.5-coder:7b` | **PASS** | 4 | 4 | 0 | 67.42s | 5066 | 145 | `read_file, read_file, edit_file, run_command` |
| `01_pagination_offset` | Off-by-one pagination slice calculation | `llama3.2:1b` | **FAIL** | 4 | 3 | 2 | 26.52s | 2649 | 173 | `read_file, edit_file, write_file` |
| `02_discount_clamp` | Inverted min/max clamp on discount price | `qwen2.5-coder:7b` | **PASS** | 4 | 4 | 0 | 2.88s | 4872 | 142 | `read_file, read_file, edit_file, run_command` |
| `02_discount_clamp` | Inverted min/max clamp on discount price | `llama3.2:1b` | **FAIL** | 4 | 3 | 2 | 2.02s | 2542 | 449 | `read_file, edit_file, write_file` |
| `03_lru_cache_eviction` | LRU cache evicts most-recently-used instead of least-recently-used | `qwen2.5-coder:7b` | **PASS** | 6 | 7 | 0 | 4.45s | 8309 | 248 | `read_file, read_file, edit_file, run_command, run_command, read_file, run_command` |
| `03_lru_cache_eviction` | LRU cache evicts most-recently-used instead of least-recently-used | `llama3.2:1b` | **FAIL** | 6 | 6 | 0 | 5.29s | 4417 | 307 | `edit_file, edit_file, edit_file, edit_file, edit_file, edit_file` |
| `04_slugify_normalization` | Slug generator forgets lowercase conversion and hyphen collapsing | `qwen2.5-coder:7b` | **PASS** | 6 | 7 | 0 | 3.04s | 6781 | 164 | `read_file, read_file, edit_file, run_command, read_file, run_command, read_file` |
| `04_slugify_normalization` | Slug generator forgets lowercase conversion and hyphen collapsing | `llama3.2:1b` | **FAIL** | 5 | 4 | 0 | 3.42s | 4187 | 708 | `read_file, edit_file, write_file, run_command` |
| `05_safe_mean_empty` | Weighted mean crashes on zero total weight and divides by wrong denominator | `qwen2.5-coder:7b` | **PASS** | 4 | 4 | 0 | 2.63s | 4863 | 123 | `read_file, read_file, edit_file, run_command` |
| `05_safe_mean_empty` | Weighted mean crashes on zero total weight and divides by wrong denominator | `llama3.2:1b` | **FAIL** | 5 | 4 | 0 | 5.67s | 6384 | 1126 | `read_file, write_file, run_command, run_command` |
| `06_moving_average_window` | Moving average slices wrong trailing window length | `qwen2.5-coder:7b` | **PASS** | 6 | 10 | 0 | 6.87s | 8895 | 461 | `read_file, read_file, edit_file, run_command, read_file, read_file, read_file, read_file, read_file, read_file` |
| `06_moving_average_window` | Moving average slices wrong trailing window length | `llama3.2:1b` | **FAIL** | 6 | 14 | 14 | 9.93s | 10276 | 2290 | `read_file, read_file, read_file, read_file, read_file, read_file, read_file, read_file, read_file, read_file, read_file, read_file, read_file, read_file` |
| `07_deep_merge_override` | Config merge keeps base value instead of override value | `qwen2.5-coder:7b` | **PASS** | 4 | 4 | 0 | 3.03s | 5163 | 152 | `read_file, read_file, edit_file, run_command` |
| `07_deep_merge_override` | Config merge keeps base value instead of override value | `llama3.2:1b` | **FAIL** | 3 | 4 | 1 | 3.83s | 2553 | 823 | `read_file, edit_file, write_file, run_command` |
| `08_token_bucket_cap` | Token bucket refill exceeds maximum capacity | `qwen2.5-coder:7b` | **PASS** | 6 | 7 | 0 | 4.04s | 7868 | 201 | `read_file, read_file, edit_file, run_command, run_command, run_command, run_command` |
| `08_token_bucket_cap` | Token bucket refill exceeds maximum capacity | `llama3.2:1b` | **FAIL** | 4 | 6 | 5 | 9.92s | 4130 | 862 | `read_file, write_file, edit_file, run_command, edit_file, run_command` |
| `09_env_parser_equals` | Key-value parser breaks when value contains '=' character | `qwen2.5-coder:7b` | **PASS** | 5 | 5 | 0 | 4.74s | 6365 | 314 | `read_file, read_file, edit_file, run_command, write_file` |
| `09_env_parser_equals` | Key-value parser breaks when value contains '=' character | `llama3.2:1b` | **FAIL** | 4 | 3 | 0 | 2.57s | 3258 | 580 | `read_file, edit_file, write_file` |
| `10_retry_backoff_exponent` | Exponential backoff multiplies instead of exponentiating base factor | `qwen2.5-coder:7b` | **PASS** | 5 | 5 | 0 | 4.19s | 6150 | 272 | `read_file, read_file, edit_file, run_command, write_file` |
| `10_retry_backoff_exponent` | Exponential backoff multiplies instead of exponentiating base factor | `llama3.2:1b` | **PASS** | 3 | 5 | 0 | 3.32s | 2646 | 704 | `read_file, edit_file, write_file, run_command, read_file` |
