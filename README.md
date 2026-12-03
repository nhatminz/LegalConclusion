# LegalConclusion

Chuẩn bị dataset 570 bản án theo Rule Application, sau đó sinh rubric tiếng Việt cho một kết luận chung của mỗi bản án. Generator và Quality Judge dùng hai API client độc lập. Rubric final có dạng `{"rubrics":{"criteria":[{"criterion_id":"C1","description":"…","evidence":"…"}]}}`.

## Cài đặt trên B200

Chạy từ thư mục source. `PROJECT_ROOT` là thư mục dữ liệu và outputs trên B200. Nếu source nằm ở checkout khác, vào checkout đó trước và giữ `PROJECT_ROOT` trỏ tới storage.

```bash
cd /workspace/storage-shared/nlp/users/minhpn19/LegalConclusion
export PROJECT_ROOT=/workspace/storage-shared/nlp/users/minhpn19/LegalConclusion

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook,test]'
python -m ipykernel install --sys-prefix --name legal-conclusion --display-name 'Python (LegalConclusion)'
```

Cần Python 3.10 trở lên.

## 1. Chuẩn bị dataset

```bash
python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=legal-conclusion \
  --output prepare_conclusion_dataset.executed.ipynb \
  prepare_conclusion_dataset.ipynb
```

Có thể mở [prepare_conclusion_dataset.ipynb](prepare_conclusion_dataset.ipynb) trong Jupyter và chạy với kernel **Python (LegalConclusion)**. Notebook mặc định đọc hai file sau.

- `/workspace/storage-shared/nlp/users/minhpn19/LegalApplication/input/input_temp_18_11/input_conclusion.jsonl`
- `/workspace/storage-shared/nlp/users/haipl/IssueSpotting/600_rule_application_v2.jsonl`

Đầu ra là `$PROJECT_ROOT/input/temp_570_conclusion.jsonl`. Notebook ưu tiên facts khớp chính xác, sau đó dùng Unicode NFC và chuẩn hóa khoảng trắng. Khi facts bị trùng, notebook có thể dùng `input.application` và `expected_answer` của hai nguồn để phân biệt các cặp có đủ căn cứ. Báo cáo ghi số dòng và ứng viên của các trường hợp còn mơ hồ, nhóm dữ liệu trùng, các mẫu loại, phân bố category và các mẫu đổi issues hoặc rules. Nếu mapping chưa đạt, xem báo cáo trước khi xuất dataset. Giá trị `citation_str: null` được giữ nguyên khi nguồn Rule Application dẫn cả văn bản.

Notebook dùng toàn bộ file Conclusion làm nguồn đối chiếu và ghi số dòng thực tế trong báo cáo. Mặc định, chỉ xuất khi ghép được đúng 570 bản án từ 570 dòng Rule Application. Đặt `EXPECTED_CONCLUSION_COUNT` nếu cần kiểm tra thêm số dòng của một phiên bản nguồn Conclusion cụ thể.

Có thể đặt `CONCLUSION_SOURCE_JSONL`, `APPLICATION_SOURCE_JSONL`, `PREPARED_OUTPUT_JSONL` và `EXPECTED_APPLICATION_COUNT` để chạy với nguồn khác hoặc fixture.

## 2. Chạy thử 10 samples

```bash
RUN_ID=smoke10 LIMIT=10 CONCURRENCY=10 bash scripts/generate_rubrics.sh
```

Pipeline kiểm tra đủ 570 records đầu vào rồi chọn 10 records đầu tiên. File thử mặc định nằm tại `$PROJECT_ROOT/input/final/final_rule_conclusion_smoke10.jsonl`.

Trong terminal tương tác, `tqdm` cập nhật sau khi mỗi sample hoàn tất hoặc thất bại vì lỗi kỹ thuật. `completed` gồm cả mẫu đã có trong checkpoint khi resume. `failed` đếm số mẫu thất bại trong lượt hiện tại.

## 3. Chạy đủ 570 samples

```bash
RUN_ID=conclusion570 LIMIT=all bash scripts/generate_rubrics.sh
```

Khi đủ 570 rubric, pipeline xuất `$PROJECT_ROOT/input/final/final_570_rule_conclusion.jsonl` theo thứ tự input. File giữ tất cả trường của record đã chuẩn bị và bổ sung `rubrics`. Pipeline lưu từng sample hoàn tất vào journal ngay. Trong lúc chạy hoặc nếu còn lỗi kỹ thuật, đọc `rubric_records.jsonl` để xem phần đã hoàn tất. Giá trị `completed_with_errors` trong summary đi kèm exit code 1 và danh sách mẫu cần resume.

Hai role mặc định gọi `http://172.29.116.48:8000/v1` với `DeepSeek-V4.1-Flash-1017`, `max_tokens=65536` và `chat_template_kwargs={"thinking":true,"reasoning_effort":100}`. Mỗi batch mặc định có 100 mẫu và tối đa 100 mẫu có thể hoạt động đồng thời qua toàn bộ workflow. Mỗi mẫu có tối đa bốn vòng sửa sau lần sinh đầu tiên. Khi Judge chưa duyệt sau vòng 4, pipeline lưu candidate được xếp cao nhất dựa trên lỗi correctness, thiếu sót coverage và các lỗi major/minor. Cảnh báo và lỗi còn lại nằm trong journal riêng.

## 4. Resume và đọc kết quả

Giữ nguyên `RUN_ID`, `LIMIT`, input, output, model, cấu hình sinh và phiên bản code của lượt chạy. Có thể điều chỉnh concurrency, batch size, timeout, retry hoặc API key khi resume.

```bash
RESUME=1 RUN_ID=conclusion570 LIMIT=all bash scripts/generate_rubrics.sh
# Nếu lượt cần tiếp tục là smoke10
RESUME=1 RUN_ID=smoke10 LIMIT=10 CONCURRENCY=10 bash scripts/generate_rubrics.sh
```

Resume bỏ qua các sample đã hoàn tất và bắt đầu từ bước chưa được lưu đối với sample đang dở. Ví dụ, nếu đã lưu candidate nhưng Judge gặp lỗi kỹ thuật, resume sẽ tiếp tục từ Judge với candidate đã lưu. Khi journal đầy đủ, có thể tái xuất một file final bị thiếu mà không gọi API.

```bash
tail -f "$PROJECT_ROOT/outputs/conclusion570/run.log"
cat "$PROJECT_ROOT/outputs/conclusion570/rubric_generation_summary.json"
```

Mỗi lượt chạy lưu các file sau trong `$PROJECT_ROOT/outputs/<RUN_ID>/`.

| File | Nội dung |
| --- | --- |
| `config.json` | Cấu hình, checksum input và code |
| `rubric_steps.jsonl` | Checkpoint từng bước thành công, gồm lần gọi API và kết quả |
| `rubric_records.jsonl` | Dataset record của mẫu hoàn tất cùng metadata chọn rubric |
| `rubric_quality_reviews.jsonl` | Candidate, feedback và revision notes của từng lượt Judge. Sự kiện `final_selection` lưu candidate được chọn |
| `rubric_warnings.jsonl` | Mẫu đã lưu sau bốn vòng sửa với lỗi chất lượng còn lại |
| `errors.jsonl` | Lỗi kỹ thuật và các lần gọi API của bước thất bại |
| `rubric_generation_summary.json` | Số completed, failed, pending, approved, warnings, criteria, revisions và lần gọi API theo role. Retry HTTP và JSON được đếm riêng với các bước logic |
| `run.log` | Log xử lý theo role, startup, retry, lỗi và kết quả từng sample |

### Xử lý HTTP 400

Khi log báo engine đã chọn `xgrammar` và request chuyển sang `guidance`, cập nhật ba schema `generation`, `revision` và `quality_judge`. Regex của `criterion_id` tự yêu cầu ID khác rỗng, nên bỏ `minLength` dư thừa ở trường này giúp vLLM dùng `xgrammar` với `response_format=json_schema`. [Bộ kiểm tra schema của vLLM](https://docs.vllm.ai/en/stable/api/vllm/v1/structured_output/backend_xgrammar/#vllm.v1.structured_output.backend_xgrammar.has_xgrammar_unsupported_json_features)

Thử một sample với cấu hình đang lỗi và xem `server_error` trong `errors.jsonl` hoặc dòng `Sample failed` trong `run.log`.

```bash
RUN_ID=probe_http400 LIMIT=1 BATCH_SIZE=1 CONCURRENCY=1 bash scripts/generate_rubrics.sh
tail -n 1 "$PROJECT_ROOT/outputs/probe_http400/errors.jsonl"
```

Nếu server từ chối `json_schema`, đặt `GENERATOR_RESPONSE_FORMAT=json_object` trong lượt thử mới khi endpoint hỗ trợ chế độ đó. Nếu lỗi xuất phát từ Judge, dùng `JUDGE_RESPONSE_FORMAT=json_object`. Pipeline vẫn kiểm tra schema trong Python. Nếu lỗi báo `max_tokens` hoặc context, điều chỉnh `GENERATOR_MAX_OUTPUT_TOKENS` hoặc `JUDGE_MAX_OUTPUT_TOKENS` theo giới hạn endpoint và độ dài prompt. Nếu lỗi báo model, kiểm tra URL và tên model của role tương ứng.

Khi gặp ba lỗi HTTP 400 giống nhau ở một bước chưa có kết quả thành công, pipeline dừng nhận sample mới và ghi `stopped_on_repeated_http_400` trong summary. Sample chưa bắt đầu vẫn là `pending`. Nếu server được sửa mà cấu hình request và phiên bản code giữ nguyên, resume lượt đó. Nếu đổi token budget, response format, URL hoặc model, dùng `RUN_ID` mới.

## Biến môi trường

Sửa giá trị mặc định sau `:-` ở đầu [scripts/generate_rubrics.sh](scripts/generate_rubrics.sh) hoặc truyền biến khi chạy lệnh. Các biến có tiền tố `GENERATOR_` và `JUDGE_` cho phép cấu hình hai role riêng. Giá trị trống dùng cấu hình chung.

```bash
RUN_ID=smoke_custom LIMIT=10 CONCURRENCY=5 BATCH_SIZE=10 \
  GENERATOR_BASE_URL=http://generator-host:8000/v1 GENERATOR_MODEL=generator-model \
  GENERATOR_REASONING_EFFORT=100 \
  JUDGE_BASE_URL=http://judge-host:8000/v1 JUDGE_MODEL=judge-model \
  JUDGE_REASONING_EFFORT=75 \
  bash scripts/generate_rubrics.sh
```

Với mỗi role, pipeline ưu tiên effort riêng, rồi thinking mode riêng, effort chung và thinking mode chung. Effort chấp nhận số nguyên 1–100 hoặc `low=25`, `high=50`, `xhigh=75`, `max=100` theo DeepSeek vLLM. Đặt thinking mode là `default` để bỏ `chat_template_kwargs` khi endpoint dùng cấu hình reasoning riêng. `on` hoặc `off` chỉ gửi cờ `thinking`.

`CONCURRENCY` giới hạn số sample đang chạy đồng thời qua toàn bộ các bước và vòng sửa. `BATCH_SIZE` là số sample trong mỗi đợt, nên mức đồng thời thực tế cũng bị giới hạn bởi số sample của đợt. `LIMIT` là tổng số sample được chọn từ đầu file. Cấu hình đã áp dụng cho hai role được lưu trong `config.json` và `run.log`.

| Biến | Mặc định |
| --- | --- |
| `PROJECT_ROOT` | `/workspace/storage-shared/nlp/users/minhpn19/LegalConclusion` |
| `INPUT_JSONL`, `FINAL_OUTPUT_JSONL`, `OUTPUT_DIR` | Đường dẫn theo `PROJECT_ROOT` |
| `RUN_ID`, `RESUME`, `LIMIT`, `EXPECTED_COUNT` | ID tự tạo, `0`, `all`, `570` |
| `BASE_URL`, `MODEL`, `THINKING_MODE`, `REASONING_EFFORT` | `http://172.29.116.48:8000/v1`, `DeepSeek-V4.1-Flash-1017`, `deepseek_vllm_max`, trống |
| `GENERATOR_BASE_URL`, `GENERATOR_MODEL`, `GENERATOR_THINKING_MODE`, `GENERATOR_REASONING_EFFORT` | Dùng cấu hình chung khi để trống |
| `JUDGE_BASE_URL`, `JUDGE_MODEL`, `JUDGE_THINKING_MODE`, `JUDGE_REASONING_EFFORT` | Dùng cấu hình chung khi để trống |
| `API_KEY`, `GENERATOR_API_KEY`, `JUDGE_API_KEY` | `EMPTY`. Hai role dùng `API_KEY` nếu chưa đặt key riêng |
| `BATCH_SIZE`, `CONCURRENCY`, `MAX_OUTPUT_TOKENS` | `100`, `100` (chấp nhận 1–100), `65536` |
| `RESPONSE_FORMAT` | `json_schema`. Có thể chọn `json_object` và pipeline vẫn kiểm tra schema tại client |
| `GENERATOR_MAX_OUTPUT_TOKENS`, `JUDGE_MAX_OUTPUT_TOKENS`, `GENERATOR_RESPONSE_FORMAT`, `JUDGE_RESPONSE_FORMAT` | Dùng cấu hình chung khi để trống |
| `API_TIMEOUT_SECONDS`, `API_MAX_RETRIES`, `JSON_RETRIES`, `RETRY_BACKOFF_SECONDS` | `1800`, `3`, `2`, `2` |
| `PYTHON_BIN` | `python3` |

## Đánh giá model Rule Conclusion trên B200

Pipeline đánh giá đọc rubric đã chỉnh tay từ `$PROJECT_ROOT/input/final/final_570_rule_conclusion_revised.jsonl` theo mặc định. Dùng `INPUT_JSONL` để chọn phiên bản benchmark khác. Model nhận toàn bộ facts, issues, rules và application. Trường `input` có thể là object JSON, chuỗi chứa object JSON, hoặc văn bản đầu vào đã trình bày sẵn. Với văn bản, đặt gold và rubric ở các trường riêng của record. Judge nhận thêm gold, rubric và nguyên văn bài làm. Judge chấm theo ý nghĩa pháp lý và giải thích cụ thể nội dung model đã trả lời đúng, sai hoặc còn thiếu ở từng criterion. Các artifact nằm trong `$PROJECT_ROOT/outputs/evaluation/<RUN_ID>/` theo mặc định.

### Kiểm tra dataset và chạy thử

Vào checkout trên B200 và dùng môi trường Python đã cài dự án. Endpoint mặc định của model được đánh giá là `http://127.0.0.1:8001/v1` với model `Qwen/Qwen3-4B`. Đặt lại URL và model nếu server của bạn dùng giá trị khác.

```bash
cd /workspace/storage-shared/nlp/users/minhpn19/LegalConclusion
source .venv/bin/activate
python -m pip install -e .

MODE=validate-only RUN_ID=eval_validate bash scripts/evaluate_conclusion.sh
```

`validate-only` kiểm tra toàn bộ dataset và cấu hình, rồi ghi báo cáo với số lệnh gọi API bằng không. `counts.input` là số mẫu thực tế trong file. `LIMIT=all` chọn toàn bộ file. `LIMIT=N` chọn tối đa N mẫu đầu tiên và pipeline vẫn kiểm tra toàn bộ dataset đầu vào.

```bash
MODE=full RUN_ID=eval_smoke10 LIMIT=10 BATCH_SIZE=10 \
  GENERATOR_CONCURRENCY=5 JUDGE_CONCURRENCY=5 bash scripts/evaluate_conclusion.sh

MODE=full RUN_ID=eval_qwen3_full LIMIT=all bash scripts/evaluate_conclusion.sh
```

### Đổi model được đánh giá

Sửa các biến ở đầu [scripts/evaluate_conclusion.sh](scripts/evaluate_conclusion.sh) hoặc truyền chúng từ terminal. Ví dụ sau giả định model Llama đã được phục vụ tại cổng 8002.

```bash
MODE=full RUN_ID=eval_llama_smoke10 LIMIT=10 \
  GENERATOR_BASE_URL=http://127.0.0.1:8002/v1 \
  GENERATOR_MODEL=meta-llama/Llama-3.1-8B-Instruct \
  GENERATOR_THINKING_MODE=default \
  bash scripts/evaluate_conclusion.sh
```

Model được đánh giá mặc định dùng `default`, tức là dùng cấu hình thinking của endpoint. Đặt `qwen3_on` hoặc `qwen3_off` với Qwen3 để gửi `enable_thinking`. Với DeepSeek V4, `deepseek_vllm_max` gửi effort `100`. Các mức `low`, `high`, `xhigh`, `max` tương ứng `25`, `50`, `75`, `100`. Nếu đặt `*_REASONING_EFFORT` rõ ràng cùng chế độ DeepSeek đang bật thinking, giá trị effort được ưu tiên. Cấu hình effort cùng với `default`, `off` hoặc chế độ của họ model khác được báo lỗi. Khi để trống cả hai biến của Judge, model DeepSeek mặc định dùng effort `100`.

`BATCH_SIZE` định kích thước mỗi đợt. `GENERATOR_CONCURRENCY` và `JUDGE_CONCURRENCY` đặt số request song song cho hai bước. Hai thanh `tqdm` hiển thị trạng thái theo tổng số mẫu được chọn. Resume bắt đầu từ checkpoint đã có. Trong `judge-only`, thanh Generation hiển thị số bài làm được nhập. Chi tiết từng cuộc gọi và lần retry nằm trong `run.log`.

### Chấm bài làm đã lưu và resume

Để chấm lại bài làm từ một phiên bản Judge trước, tạo `RUN_ID` mới ở chế độ `judge-only` và trỏ `GENERATION_JSONL` tới file bài làm của run cũ. Dùng cùng phiên bản dataset qua `INPUT_JSONL`. Pipeline đối chiếu hash bài làm, dữ liệu và ID từng mẫu, rồi lưu điểm của Judge hiện tại vào run mới. Nếu nguồn chỉ có một phần bài làm, `summary.json` liệt kê các mẫu còn thiếu dưới `missing_generation_doc_names`.

```bash
MODE=judge-only RUN_ID=eval_qwen3_rejudge LIMIT=all \
  GENERATION_JSONL="$PWD/outputs/evaluation/eval_qwen3_full/generations.jsonl" \
  bash scripts/evaluate_conclusion.sh
```

Resume yêu cầu cùng `RUN_ID`, `MODE`, `LIMIT`, dataset, cấu hình request và checksum của prompt, schema và code. Có thể thay đổi batch, concurrency, timeout, retry và API key. Với `judge-only`, giữ cùng file nguồn và nội dung của file. Nếu bước Judge lỗi sau khi bài đã lưu, resume đọc lại bài từ checkpoint và gọi lại Judge.

```bash
MODE=full RESUME=1 RUN_ID=eval_qwen3_full LIMIT=all bash scripts/evaluate_conclusion.sh

MODE=judge-only RESUME=1 RUN_ID=eval_qwen3_rejudge LIMIT=all \
  GENERATION_JSONL="$PWD/outputs/evaluation/eval_qwen3_full/generations.jsonl" \
  bash scripts/evaluate_conclusion.sh
```

### Đọc kết quả

| Artifact | Nội dung |
| --- | --- |
| `config.json` | Cấu hình, tham số thinking thực tế và checksum của dữ liệu, prompt, schema và code |
| `generations.jsonl` | Bài làm nguyên văn, model, hash nhận dạng và metadata gọi API |
| `evaluations.jsonl` | Điểm, giải thích và vấn đề tham chiếu nếu có của từng criterion, kết quả Judge nguyên văn và điểm mẫu |
| `summary.json` | Counts, Conclusion Score (CMDRS) tổng thể và theo category, cùng các mẫu chưa có điểm |
| `errors.jsonl`, `run.log` | Lỗi, lần retry và kết quả xử lý |

Conclusion Score (CMDRS) là trung bình điểm của các mẫu. Điểm mỗi mẫu bằng tổng điểm các criterion chia cho hai lần số criterion. Nếu một criterion có điểm `null` kèm lỗi tham chiếu, toàn mẫu vào `needs_review` và giữ đầy đủ điểm của các criterion còn lại. Khi `complete_score=false`, điểm báo cáo chỉ là trung bình tạm thời trên `score_denominator` mẫu đã chấm được. Kết quả toàn bộ benchmark có `counts.selected = counts.scored = counts.input`. Khi so sánh model, kiểm tra `scored_set_sha256` để xác nhận hai lượt dùng cùng tập mẫu đã chấm. Exit code `0` biểu thị validate thành công hoặc toàn bộ mẫu được chọn có điểm.

## Test trên máy phát triển

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

Tests dùng fixtures cục bộ và `httpx.MockTransport`.
