# LLM_USAGE.md — Nhật ký sử dụng công cụ LLM

**Đồ án CSC17104 – Lập trình cho Khoa học Dữ liệu (HCMUS)** · Bộ dữ liệu *League of Legends Ranked Match Data – Season 15 (EUN)*

Theo **Mục 6 – Academic integrity and use of LLMs** của đề cương đồ án:
- Nhóm chỉ sử dụng công cụ LLM như **gia sư (tutor)**: giải thích khái niệm thống kê, phương pháp phân tích, thông báo lỗi, cú pháp thư viện (`pandas`, `statsmodels`, `matplotlib`, `scikit-learn`) và phản biện quy trình kỹ thuật.
- LLM **không** được dùng để viết hộ phần phân tích, nhận xét số liệu hay bài phản tư cá nhân (`3.5.4`).
- Mọi lần sử dụng đáng kể đều ghi rõ **công cụ**, **đã hỏi gì**, **đã dùng hoặc sửa câu trả lời thế nào**; toàn bộ mã nguồn được từng thành viên tự chạy, đối chiếu số liệu trên notebook thực tế và chịu trách nhiệm giải thích từng dòng code trong buổi vấn đáp cá nhân.

**Quy ước cột "Mức dùng"**

| Ký hiệu | Ý nghĩa |
|:--:|:--|
| **G** | Chỉ giải thích: LLM giải thích khái niệm, phương pháp, hàm thư viện hoặc cách đọc kết quả; thành viên tự viết code. |
| **G+C** | Giải thích kèm code mẫu: thành viên xem code mẫu để hiểu cách viết, tự đưa vào notebook/module, chạy lại và kiểm tra. |

---

## 1. Nguyễn Duy Đạt (MSSV: 24122014 — Q1, Q2 & Tích hợp repo)

* **Công cụ:** Antigravity (Gemini).
* **Thời gian:** 02/11 – 29/11/2026.
* **Phạm vi:** `notebooks/01_collection_exploration.ipynb`, `notebooks/02a_analysis_dat_q1_q2.ipynb`, `src/preprocessing.py`, `src/visualization.py`, `src/fetch_ddragon.py`, cấu trúc repo & tích hợp nhánh `Phat` / `tai`.

### 1.1. Cách làm việc với LLM

Đạt làm việc với Antigravity theo vai trò gia sư qua từng mốc công việc: hỏi cách tổ chức cấu trúc thư mục và quy ước nhóm cột cho EDA; hỏi phương pháp thống kê cho từng câu hỏi (`Logit`, Odds Ratio, Bootstrap CI, Chi-square, Cramér's V, Wilson CI); hỏi cách chẩn đoán lỗi kỹ thuật (`Singular matrix`, `git rm --cached`) và rà soát dấu hiệu *data leakage*. Với mọi gợi ý từ LLM, Đạt tự chạy lại code trên máy, đối chiếu trực tiếp từng con số từ output notebook, tự viết phần bình luận/nhận xét và kiểm thử tự động toàn bộ notebook trước khi chốt lên `main`.

### 1.2. Bảng tổng hợp

| # | Bước | Mục / Tệp liên quan | Mức dùng | Lựa chọn / kiểm chứng chính của Đạt |
|:--:|:--|:--|:--:|:--|
| 1 | Phân nhóm 69 cột & kế hoạch 5 giai đoạn | Đề cương nhóm, EDA | G | Chia rõ cột số (Tài) và cột phân loại/mục tiêu (Phát); tách 2 câu/người |
| 2 | Cấu hình `.gitignore`, `environment.yml` & 6 cụm EDA | `.gitignore`, `environment.yml`, `01_collection_exploration.ipynb` | G+C | Kiểm tra `git status` không theo dõi CSV 31 MB; đối chiếu số liệu EDA (`59` trận `<15` phút, `99.19%` `mastery_lastPlayTime` sau trận) |
| 3 | Hoàn thiện 6 câu hỏi chuẩn D1–D6 & rà rỉ | `02a_analysis_dat_q1_q2.ipynb` | G | Thống nhất loại `mastery_*` và `solo_lp/wins/losses` khỏi bài toán ML |
| 4 | Thiết kế module dùng chung trong `src/` | `src/preprocessing.py`, `src/visualization.py`, `src/fetch_ddragon.py` | G+C | Đối chiếu khớp `170/170` tướng Riot Data Dragon; tái sử dụng thống nhất cho Q1–Q2 |
| 5 | Q1 (Mục tiêu lớn): Logit & lỗi `Singular matrix` | `02a_analysis_dat_q1_q2.ipynb` | G+C | Tự phát hiện `delta_baron == 0` ở trận `< 25` phút; tách 2 mô hình Neutral vs All Objectives |
| 6 | Q2 (Chân dung MVP): Chi-square, Cramér's V & độ nhạy | `02a_analysis_dat_q1_q2.ipynb` | G+C | Lọc `6,719` đội thắng hợp lệ; kiểm tra độ nhạy ở 3 ngưỡng Top 10% / 15% / 20% |
| 7 | Soát chéo D1–D6 & chẩn đoán rò rỉ ML | Nhánh `Phat`, `tai` & `03_ml_blue_only` | G | Đo AUC đơn biến (`unspent_gold` `0.9486`, `b_gpm` `0.9671`), xác nhận bản nháp `03_ml_blue_only` bị rò rỉ hậu nghiệm và đề xuất loại bỏ |
| 8 | Gỡ tracking CSV, sửa tham chiếu & test `nbclient` | Repo root & toàn bộ `notebooks/` | G+C | Thực hiện `git rm --cached`, sửa tham chiếu ở Cell 0 `02b_analysis_tai_Q3.ipynb`, chạy `nbclient` đạt `0` lỗi |

### 1.3. Chi tiết từng lần sử dụng

#### Lần 1 — Phân nhóm 69 cột dữ liệu & lập kế hoạch triển khai 5 giai đoạn · Mức dùng: G

* **Đạt hỏi:** Dựa trên 5 giai đoạn của đề cương môn học và bộ dữ liệu 69 cột, nên chia nhỏ công việc EDA và phân tích giữa 3 thành viên như thế nào để tránh chồng chéo?
* **AI hướng dẫn:** Đề xuất tách EDA thành bảng biến số học vs bảng biến phân loại/mục tiêu trước khi tổng hợp theo 6 cụm cột trọng tâm cho Q1–Q6; gợi ý phân công mỗi thành viên phụ trách trọn vẹn 2 câu hỏi để tự chủ phần tiền xử lý, mô hình và diễn giải.
* **Đạt đã dùng / sửa:** Đối chiếu với đề cương để phân công Tài làm `01_numeric_exploration.ipynb` (Q3, Q4) và Phát làm `01_non_numeric_exploration.ipynb` (Q5, Q6); Đạt phụ trách Q1, Q2 và phần tổng hợp quy trình thu thập/EDA.

#### Lần 2 — Cấu hình `.gitignore`, `environment.yml` & chọn 6 cụm cột cho EDA · Mức dùng: G+C

* **Đạt hỏi:** Làm sao chặn file CSV thô dung lượng lớn và các ghi chú nội bộ không bị đẩy nhầm lên GitHub, chuẩn hóa môi trường Conda, và trình bày phần EDA tổng hợp cho đúng trọng tâm đề yêu cầu?
* **AI hướng dẫn:** Giải thích các quy tắc `.gitignore` cho `data/raw/*`, `*.csv`, giữ ngoại lệ `!src/data/*.csv`; gợi ý cấu trúc `environment.yml` ghim phiên bản `pandas`, `statsmodels`, `scikit-learn`, `nbclient`; nhắc lại yêu cầu đề chỉ đi sâu vào các cụm cột phục vụ trực tiếp Q1–Q6.
* **Đạt đã dùng / sửa:** Kiểm tra thực tế bằng `git status` để chắc chắn CSV 31 MB không nằm trong vùng theo dõi; đối chiếu kết quả thực thi trên `68,300` dòng / `6,830` trận (`59` trận `<15` phút, `99.19%` dòng có `mastery_lastPlayTime` sau khi kết thúc trận) để tự viết phần tổng hợp ở `01_collection_exploration.ipynb`.

#### Lần 3 — Hoàn thiện bộ 6 câu hỏi đạt chuẩn D1–D6 & rà soát bẫy Data Leakage · Mức dùng: G

* **Đạt hỏi:** Làm thế nào để các câu hỏi của nhóm không rơi vào dạng đếm/tổng hợp đơn giản (*weak questions*), đảm bảo độ sâu D1–D6 và tránh rò rỉ dữ liệu ở câu ML?
* **AI hướng dẫn:** Giải thích vai trò của từng tiêu chí D1–D6 (dữ liệu ngoài, chuyển đổi đơn vị quan sát, kiểm soát biến nhiễu, đa kiểm định, kiểm tra độ vững) và chỉ ra nhóm cột thống kê hậu trận / thống kê tài khoản (`mastery_*`, `solo_lp`, `solo_wins`, `solo_losses`) có thể bị thu thập sau trận.
* **Đạt đã dùng / sửa:** Cùng Tài và Phát đối chiếu lại phát hiện EDA về `mastery_lastPlayTime`, thống nhất giữ nguyên ranh giới trước trận `00:00` cho Q4 và tách rõ các biến kiểm soát cho Q1, Q2, Q5, Q6.

#### Lần 4 — Thiết kế module dùng chung trong `src/` · Mức dùng: G+C

* **Đạt hỏi:** Nên tách phần tải/làm sạch dữ liệu, gọi Riot Data Dragon và cấu hình biểu đồ dùng chung vào các file `.py` trong `src/` như thế nào cho gọn và tái chạy được?
* **AI hướng dẫn:** Gợi ý tách `src/preprocessing.py`, `src/visualization.py` và `src/fetch_ddragon.py` (kèm script tải bảng tướng/vật phẩm vào `src/data/`); cung cấp khung hàm đọc và kiểm tra khóa ghép Data Dragon.
* **Đạt đã dùng / sửa:** Tự chạy kiểm tra khớp khóa Data Dragon đạt `170/170` tướng và `208/208` vật phẩm (trong `item0–5`); chỉnh lại hàm tiền xử lý để log đầy đủ số dòng `68,300 → 67,710` dòng (`6,771` trận sau lọc `<15` phút) cho Q1 và `6,719` đội thắng hợp lệ cho Q2.

#### Lần 5 — Q1 (Mục tiêu lớn): Logit đa biến, Bootstrap CI & lỗi `Singular matrix` · Mức dùng: G+C

* **Đạt hỏi:** Khi chạy `statsmodels.Logit` phân nhóm trận `< 25` phút ở Q1 thì gặp lỗi `Singular matrix`; nguyên nhân là gì và xử lý thế nào mà vẫn giữ được ý nghĩa phân tích giữa các mục tiêu?
* **AI hướng dẫn:** Giải thích `Singular matrix` xảy ra khi có cột hằng số hoặc cộng tuyến hoàn hảo trong tập con dữ liệu; gợi ý kiểm tra tần suất xuất hiện của từng biến mục tiêu theo nhóm thời lượng và dùng Bootstrap CI song song với kiểm định hệ số.
* **Đạt đã dùng / sửa:** Kiểm tra dữ liệu nhóm `< 25` phút và xác nhận `delta_baron == 0` gần như toàn bộ (Baron xuất hiện muộn ở phút 25 trong Season 15); từ đó Đạt loại `delta_baron` khỏi mô hình nhóm `< 25` phút và chủ động tách riêng mô hình **Neutral Objectives** vs **All Objectives** để bóc tách hiệu ứng trung gian của Trụ, rồi chạy `nbclient` xác minh lại toàn bộ bảng số liệu.

#### Lần 6 — Q2 (Chân dung MVP): Chi-square, Cramér's V, Wilson CI & kiểm tra độ nhạy · Mức dùng: G+C

* **Đạt hỏi:** Để so sánh tỷ lệ giành MVP giữa các vị trí (`TOP`, `JUNGLE`, `MIDDLE`, `BOTTOM`, `UTILITY`) và kiểm chứng độ ổn định khi đổi ngưỡng định nghĩa MVP, nên dùng kiểm định và cỡ hiệu ứng nào?
* **AI hướng dẫn:** Giải thích dùng Chi-square kết hợp Cramér's V để đo mức độ phụ thuộc tổng thể, Wilson 95% CI cho tỷ lệ từng vị trí, và đề xuất kiểm tra độ nhạy theo nhiều ngưỡng điểm/tỷ trọng (top 10%, 15%, 20%).
* **Đạt đã dùng / sửa:** Áp dụng trên `6,719` đội thắng hợp lệ, tự kiểm tra độ ổn định kết luận qua cả 3 ngưỡng và tự viết phần giải thích thiên lệch theo vị trí/vai trò trong `02a_analysis_dat_q1_q2.ipynb`.

#### Lần 7 — Soát chéo nhánh `Phat` & `tai` theo D1–D6 và chẩn đoán Data Leakage ở bản nháp ML · Mức dùng: G

* **Đạt hỏi:** Bản nháp `03_ml_blue_only.ipynb` của Tài đạt accuracy/AUC gần `0.99` khi chỉ giữ các cột phía Đội Xanh và bỏ cột Đội Đỏ — liệu như vậy đã hết rò rỉ dữ liệu chưa hay vẫn còn rò rỉ hậu nghiệm?
* **AI hướng dẫn:** Giải thích hiện tượng *leaky proxy*: ngay cả khi bỏ hoàn toàn cột Đội Đỏ, các biến tổng hợp cuối trận của riêng Đội Xanh (như vàng kiếm được, vàng đã tiêu, sát thương, GPM) vẫn mã hóa trực tiếp kết quả thắng/thua thông qua độ dài giao tranh cuối trận và số vàng dư trước khi phá nhà chính; gợi ý đo AUC đơn biến từng feature để kiểm chứng trực tiếp.
* **Đạt đã dùng / sửa:** Đạt chạy kiểm chứng và ghi nhận riêng biến `unspent_gold` đã cho AUC đơn biến `0.9486`, còn `b_gpm` đạt `0.9671` (khiến bản nháp lên AUC `0.997`), qua đó thống nhất với Tài xóa bỏ `03_ml_blue_only.ipynb` và giữ bản sạch tại `00:00` (`03_ml_question.ipynb`).

#### Lần 8 — Gỡ tracking CSV 31 MB, sửa tham chiếu & kiểm thử toàn bộ notebook · Mức dùng: G+C

* **Đạt hỏi:** File CSV lớn lỡ nằm trong lịch sử commit ở nhánh trước phải gỡ tracking thế nào mà không mất file ở máy local, và làm sao kiểm tra nhanh toàn bộ notebook chạy lại từ đầu đến cuối không lỗi?
* **AI hướng dẫn:** Hướng dẫn dùng `git rm --cached` kèm `.gitignore` để bỏ theo dõi trên Git nhưng giữ file trên đĩa, và chạy `nbclient` thực thi tuần tự từng notebook từ cell đầu đến cell cuối.
* **Đạt đã dùng / sửa:** Thực hiện `git rm --cached` (và khôi phục an toàn bản CSV local 31 MB sau khi merge), sửa tham chiếu ở Cell 0 của `02b_analysis_tai_Q3.ipynb` sang `03_ml_question.ipynb`, chạy lại toàn bộ các notebook bằng `nbclient` đạt `0` lỗi và tự đối chiếu số liệu vào phần tổng hợp `04_summary_reflection.ipynb` cùng `README.md`.

### 1.4. Cách Đạt kiểm chứng câu trả lời của AI

* Kiểm tra `git status` và kích thước các tệp được theo dõi sau `git rm --cached` để bảo đảm không đưa file CSV 31 MB hoặc ghi chú nội bộ lên GitHub.
* Chạy lại toàn bộ các notebook từ đầu đến cuối bằng `nbclient` đạt `0` lỗi trước khi merge và push lên `main`.
* Tự kiểm tra phân phối `delta_baron` ở các trận `< 25` phút để xác nhận đúng nguyên nhân lỗi `Singular matrix` trước khi sửa mô hình Q1.
* Tự kiểm chứng rò rỉ dữ liệu bằng AUC đơn biến (`unspent_gold` AUC `0.9486`, `b_gpm` AUC `0.9671`) thay vì suy đoán cảm tính về bản nháp `03_ml_blue_only.ipynb`.
* Đối chiếu trực tiếp từng con số từ output của Q1–Q6 vào bảng tổng hợp kết quả trong `04_summary_reflection.ipynb` và `README.md`; tự giữ lại phần phản tư cá nhân (`3.5.4`) để từng thành viên tự viết.

---

## 2. Nguyễn Đức Tài (MSSV: 24122051 — Q3, Q4 – ML)

* **Công cụ:** Claude (Anthropic), qua giao diện chat.
* **Phạm vi:** `notebooks/01_numeric_exploration.ipynb`, `notebooks/02b_analysis_tai_Q3.ipynb`, `notebooks/03_ml_question.ipynb`.

### 2.1. Cách làm việc với Claude

Quy tắc Tài tự đặt: AI giải thích và gợi ý, mình quyết định và tự chạy code. Số liệu trong báo cáo lấy từ output của notebook, không lấy từ câu trả lời của AI. Các đoạn kết luận viết tay trong markdown thì Tài đối chiếu lại từng số với output.

### 2.2. Bảng tổng hợp

| Giai đoạn | Mục đích hỏi AI | Mức dùng | Mức độ tin AI | Cách Tài kiểm chứng |
|:--|:--|:--:|:--:|:--|
| 1. Làm quen dữ liệu | Hiểu cột, hiểu 1 dòng là gì | G | Cao (chỉ là giải thích) | Tự `head()`, `groupby` so lại |
| 2. Khám phá & làm sạch | Gợi ý cách kiểm tra chất lượng | G+C | Trung bình | Chạy code, đối chiếu số dòng |
| 3. Đặt câu hỏi | Brainstorm, chấm theo rubric | G | Thấp (chỉ lấy ý tưởng) | Đối chiếu từng tiêu chí D1–D6 trong đề |
| 4. Q3 (kèo đối đầu) | Chọn phương pháp thống kê | G+C | Trung bình | Tự cài lại hàm, thêm `assert`, chạy lại 5 kịch bản lọc |
| 5. Q4 (ML) | Thiết kế quy trình, tránh rò rỉ | G+C | Trung bình | Tự đo AUC các cột nghi ngờ, kiểm tra mốc thời gian của `mastery_*`, `assert` thứ tự train/test |
| 6. Phản biện & viết | Soát lỗi logic, diễn giải | G | Thấp | Tự viết bản thảo trước, đọc lại từng con số với output thật |

### 2.3. Chi tiết từng giai đoạn sử dụng

#### Giai đoạn 1 — Làm quen dữ liệu · Mức dùng: G

* **Tài hỏi:** Cấu trúc 1 dòng trong CSV (`participant_id` 1–10), khác biệt giữa `NaN` với `position == "Invalid"`, và 3 cách xử lý 3 dòng `Invalid`.
* **AI hướng dẫn:** Giải thích quy ước Riot API (1–5 Đội Xanh, 6–10 Đội Đỏ), lưu ý `isna()` không bắt được chuỗi `"Invalid"`, đề xuất 3 hướng xử lý (xoá trận, gán theo vị trí phổ biến của tướng, hoặc tách nhóm riêng) và cách kiểm tra chéo giả thuyết trên dữ liệu.
* **Tài đã dùng / sửa:** Chạy `groupby("game_id").size().value_counts()` xác nhận đúng `6,830` trận × `10` dòng = `68,300` dòng; kiểm tra `win` ngược nhau giữa 2 đội; chọn gán lại 3 dòng `Invalid` theo vị trí phổ biến của tướng (in rõ danh sách sửa, giữ nguyên số dòng).

#### Giai đoạn 2 — Khám phá và làm sạch · Mức dùng: G+C

* **Tài hỏi:** Cách trình bày EDA 69 cột cho gọn mà vẫn đủ kiểm tra số học, phân loại, thiếu dữ liệu; xử lý trận `< 15` phút, ánh xạ `solo_tier` sang điểm số, bất thường tranh lane (2 `MIDDLE`, thiếu `JUNGLE`) và cách log số dòng gọn.
* **AI hướng dẫn:** Gợi ý bảng tóm tắt 1 dòng/cột + chỉ vẽ biểu đồ sâu cho các cột chính; giữ trận `< 15` phút ở bản chính rồi kiểm tra độ nhạy ở D6; ánh xạ `solo_tier` (`IRON=0` đến `CHALLENGER=9`, ghi nhận hạn chế khoảng cách bậc rank không đều); giải thích chỉ lọc tranh lane khi ghép 1–1 ở Q3 chứ không lọc ở Q4; gợi ý hàm `log()` ghi `prep_log`.
* **Tài đã dùng / sửa:** Cài bảng nhật ký `prep_log` đối chiếu số dòng sau mỗi bước; tách rạch ròi quy tắc xử lý tranh lane giữa Q3 và Q4 và ghi hạn chế của `tier_score`.

#### Giai đoạn 3 — Đặt câu hỏi nghiên cứu · Mức dùng: G

* **Tài hỏi:** Cách nâng câu hỏi từ dạng mô tả đơn giản lên chuẩn D1–D6 cho 1 câu Non-ML (Q3) và 1 câu ML (Q4), tránh bẫy mẫu nhỏ và bẫy kết quả đẹp do rò rỉ.
* **AI hướng dẫn:** Phân tích 4 bẫy của bài toán kèo đối đầu (lợi thế bên Xanh, sức mạnh riêng của tướng, đa kiểm định, độ nhạy cách làm sạch) tương ứng D2–D6; đề xuất cố định thời điểm dự đoán cho Q4 tại màn hình chọn tướng lúc `00:00` để loại toàn bộ cột trong/sau trận, đồng thời viết động lực câu hỏi sao cho cả kết quả dương tính lẫn âm tính đều có giá trị thực tiễn.
* **Tài đã dùng / sửa:** Chốt Q3 (kèo đối đầu cùng vị trí, phủ D2–D6) và Q4 (dự đoán Đội Xanh thắng từ đội hình lúc `00:00`), viết động lực câu hỏi theo hướng trung lập.

#### Giai đoạn 4 — Q3: Kèo đối đầu cùng vị trí · Mức dùng: G+C

* **Tài hỏi:** Cách quy chuẩn tên kèo A vs B không đếm đôi/không lệch góc nhìn, chọn ngưỡng số trận tối thiểu, mốc "ngang tài" theo bên đứng (`P_BLUE = 51.8%`), cách tính sức mạnh tướng không bị vòng lặp, xử lý khi ra `0` kèo thắng trận qua FDR và kiểm định tính lặp lại giữa Rank thấp/cao.
* **AI hướng dẫn:** Đề xuất quy ước tướng A đứng trước theo bảng chữ cái kèm `merge(..., validate="one_to_one")` và dấu đổi góc nhìn; chọn `n ≥ 20` kèm Wilson 95% CI; kiểm định phần dư trên `p_null` theo bên đứng; tính sức mạnh *leave-matchup-out* `(R_A - R_AB)/(N_A - n_AB)` để tính Counter Effect; dùng đối chứng dương (chênh vàng/phút) và 200 lần *placebo* chia đôi ngẫu nhiên để kiểm tra xem quy trình có đủ nhạy hay không; nhắc không gán nguyên nhân chọn tướng cho chênh sát thương/phút vì còn phụ thuộc vai trò tướng.
* **Tài đã dùng / sửa:** Loại `124` trận tranh lane (`126/13,660` đội-trận) còn `6,706` trận = `33,530` lượt đối đầu (`6,712` cặp, `281` kèo có `n ≥ 20`). Kết quả: `0` kèo thắng trận qua FDR; trên `254` kèo kiểm chứng Rank thấp/cao, thắng trận có `ρ = -0.01` (placebo 95% `[-0.06; +0.11]`), vàng/phút đạt `ρ = +0.37` (placebo 95% `[+0.32; +0.46]`), `54` kèo lệch sát thương/phút (chỉ kết luận có khác biệt đo được, không gán nhân quả). Chạy đủ 5 kịch bản D6 (`n ≥ 30`, `n ≥ 50`, bỏ `57` trận `< 15` phút, giữ tranh lane) đều cho `0` kèo thắng trận qua FDR.

#### Giai đoạn 5 — Q4: Dự đoán Đội Xanh thắng từ đội hình lúc 00:00 · Mức dùng: G+C

* **Tài hỏi:** Kiểm chứng cột nào rò rỉ dữ liệu (`mastery_*`, `solo_wins/losses/lp`, `position`), mã hóa đội hình và dữ liệu ngoài Data Dragon, chọn Time-based Split vs Group-based Split, `TimeSeriesSplit` trong `Pipeline`, metric (`Log-loss`, `AUC`, `Accuracy`), baseline `prior`, chọn LR vs HGB, đối chứng Rank (FS3), phân tích lỗi và đọc ý nghĩa hệ số.
* **AI hướng dẫn:** Gợi ý kiểm tra `mastery_lastPlayTime > end_ms`; minh họa rò rỉ bằng AUC đơn biến hậu trận; mã hóa *bag-of-champions* có dấu `170` cột (+1/-1/0) + `10` chênh lệch Data Dragon; chia 80/20 theo `start_utc` (`TimeSeriesSplit(5)` chỉ trên train, chạm test 1 lần); dùng `DummyClassifier(strategy="prior")` + bootstrap 95% CI cho `AUC` và `Δ Log-loss`; giữ nguyên mô hình chính đã chọn theo CV trước khi xem test; dùng FS3 (`+ chênh Rank`) làm đối chứng định cỡ vì `solo_tier` có thể ghi sau trận.
* **Tài đã dùng / sửa:**
  * Tự đo `mastery_lastPlayTime > end_ms` đạt `99.19%` trên `67,529` dòng có `lastPlayTime > 0`, loại toàn bộ `mastery_*` và `solo_wins/losses/lp`; minh họa AUC hậu trận (vàng `0.997`, trụ `0.993`, hạ gục `0.981`, mastery `0.559`); khớp `170/170` tướng Data Dragon; chỉ gắn cờ `lane_conflict` (không loại khỏi Q4).
  * Chia train `5,464` trận (10/01–19/02/2025, Xanh thắng `51.63%`) và test `1,366` trận (19/02–20/02/2025, Xanh thắng `52.86%`, chứa toàn bộ `264` trận Patch 15.4).
  * Chốt LR chỉ tướng theo CV (`0.6928` vs baseline `0.6929`). Trên test: LR đạt AUC `0.530 [0.499; 0.562]`, accuracy `53.1%`, `Δ Log-loss +0.0007 [-0.0002; +0.0016]` → kết luận chưa chứng minh hơn baseline; báo cáo HGB như kết quả phụ (AUC `0.554`, `Δ Log-loss +0.0046`), FS3 có Rank (AUC `0.701`, acc `65.6%`) làm đối chứng; phân tích lỗi `13` nhóm (`0/13` nhóm có CI khác `0`); đường hiệu chuẩn dao động hẹp `[0.491; 0.542]`; chỉ `12/170` tướng có CI bootstrap khác `0` (so với kỳ vọng ngẫu nhiên `8.5`, tác động `< 1` điểm %, `permutation_importance` trên HGB cao nhất chỉ `~0.00025`).

#### Giai đoạn 6 — Phản biện, kiểm chứng và rà soát diễn giải · Mức dùng: G

* **Tài hỏi:** Đóng vai giảng viên hỏi vặn 5 câu về Q3/Q4 (Tài tự trả lời trước rồi mới xem góp ý); giải thích cảnh báo `wmic` của `joblib` trên Windows; soát xem bản thảo Tóm tắt & Limitations do Tài tự viết sẵn có chỗ nào khẳng định quá mức (*overclaiming*) không.
* **AI hướng dẫn:** Góp ý bổ sung các hạn chế trung thực (mẫu `5,464` trận train mỏng để học tương tác 10 tướng; cùng một người chơi có thể xuất hiện ở cả train lẫn test; `92%` trận thuộc Patch 15.3 còn Patch 15.4 chỉ nằm ở test), phân biệt cảnh báo hệ thống `wmic` trên Windows và nhắc tránh suy diễn quá mức ở 4 cụm từ.
* **Tài đã dùng / sửa:** Ghi chú giải thích cảnh báo `wmic` trong notebook để người chạy lại không nhầm lỗi; tự chỉnh lại câu chữ trong phần Tóm tắt và Limitations sau khi đối chiếu với từng output thực tế.

### 2.4. Những chỗ điều chỉnh lại sau khi phản biện và kiểm chứng

| # | Tình huống | Điều xảy ra | Tài xử lý |
|---|---|---|---|
| 1 | Lọc trận tranh lane ở Q4 | Tài định áp dụng giống Q3, AI nói đó là rò rỉ gián tiếp | Chỉ gắn cờ `lane_conflict`, không loại, không đưa vào mô hình |
| 2 | Tune trước khi chia | Tài định `GridSearchCV` trên toàn bộ dữ liệu | Chia 80/20 theo thời gian trước, tune bằng `TimeSeriesSplit(5)` chỉ trên train, chạm test đúng 1 lần |
| 3 | Đọc accuracy 53.1% | Tài nghĩ cao hơn baseline là tốt | Kiểm tra CI của AUC và Δ Log-loss, kết luận "chưa chứng minh được" |
| 4 | Mô hình có chênh Rank | Tài định dùng làm mô hình chính vì AUC cao | Chỉ giữ làm đối chứng vì Rank có thể ghi sau trận |
| 5 | Đọc 54 kèo lệch sát thương/phút | Tài định giải thích là chọn tướng ảnh hưởng sát thương | Phần Kết luận chỉ nêu số kèo lệch, không gán nguyên nhân, vì có thể do vai trò tướng |
| 6 | Ngưỡng `n ≥ 20` | AI nói đây là đánh đổi, không có con số đúng | Giữ làm bản chính, kiểm tra thêm 30 và 50 ở D6 |
| 7 | HGB cao hơn LR trên test | Tài định đổi sang HGB làm mô hình chính | Giữ LR vì đã chọn theo CV trước khi nhìn test, báo cáo HGB như kết quả phụ |
| 8 | "12 tướng có hệ số khác 0" | Tài định viết là 12 tướng mạnh/yếu thật | So với kỳ vọng ngẫu nhiên (≈ 8.5) và độ lớn (< 1 điểm %), chỉ viết là tác động rất nhỏ |

### 2.5. Cách Tài kiểm chứng câu trả lời của AI

* Chạy mọi code trên máy và đối chiếu số dòng sau từng bước bằng bảng nhật ký `prep_log`.
* Dùng `assert` để bắt lỗi dữ liệu: mỗi đội 5 người cùng kết quả và hai đội ngược nhau; mỗi trận có 5 giá trị +1 và 5 giá trị −1; `validate="one_to_one"` khi merge kèo; train kết thúc trước khi test bắt đầu.
* Tự đo AUC của các cột nghi rò rỉ và tự so mốc thời gian của `mastery_lastPlayTime` với thời điểm kết thúc trận, thay vì chỉ nghe AI nói "cột này đáng ngờ".
* Dùng placebo và đối chứng dương (vàng/phút) ở Q3, đối chứng Rank ở Q4, để biết quy trình đo có đủ mạnh hay không.
* Các số trong ô code tóm tắt do code tự in; đoạn Kết luận viết bằng markdown do Tài tự gõ và đối chiếu từng số với output.
* Hỏi AI theo kiểu phản biện (đóng vai giảng viên), tự trả lời trước rồi mới đọc phản hồi.

---

## 3. Trần Đình Tấn Phát (MSSV: 24122046 — Q5, Q6)

* **Công cụ:** Claude (Anthropic), giao diện claude.ai.
* **Thời gian:** tuần sprint 22/11 – 29/11/2026.
* **Phạm vi:** `notebooks/02c_analysis_phat.ipynb`, `src/phat_utils.py`, các hình trong `figures/q5_*`, `figures/q6_*`.

### 3.1. Cách làm việc với Claude

Phát làm lần lượt theo các bước của kế hoạch sprint. Ở mỗi bước, Phát hỏi Claude cách làm; Claude giải thích phương pháp và thường đưa ra hai đến ba phương án kèm ưu, nhược điểm. Phát so sánh các phương án và chọn cách phù hợp hơn với dữ liệu. Với những bước Phát tự viết được thì Phát tự viết code; với những bước khó hơn (thống kê theo cụm, conditional logit, đọc cây nâng cấp vật phẩm trong JSON…) thì Phát xem code mẫu của Claude để hiểu cách viết. Sau mỗi bước, Phát **chạy lại, đối chiếu số liệu** (số dòng, số trận, các phép kiểm tra toàn vẹn) và **tự viết lại phần nhận xét** theo cách hiểu của mình.

### 3.2. Bảng tổng hợp

| # | Bước | Mục trong notebook | Mức dùng | Lựa chọn / kiểm chứng chính của Phát |
|:--:|:--|:--|:--:|:--|
| 1 | Hiểu yêu cầu, lên khung notebook | Đầu notebook | G | Chốt mục lục Q5.1–Q5.9, Q6.1–Q6.7 và bảng tiêu chí D cho mỗi câu |
| 2 | Làm sạch dữ liệu dùng chung | 1.1 | G+C | Chỉ xóa trận < 15 phút, các bất thường khác chỉ gắn cờ; 68,300 → 67,710 dòng |
| 3 | Ghép Riot Data Dragon (D1) | 1.2 | G+C | Phân loại AD/AP theo Data Dragon (biết trước trận); 170/170 tướng, 213/213 vật phẩm khớp |
| 4 | Bảng đội–trận, ghép đối thủ (D2) | 1.3 | G+C | 13,542 đội–trận; kiểm tra 5 người/đội, 1 đội thắng/trận |
| 5 | Q5 – định nghĩa biến vàng (D3) | Q5.1 | G | Gini làm thước đo chính, Top-2 share để kiểm tra độ vững |
| 6 | Q5 – kiểm soát lợi thế vàng (D4, D5) | Q5.4–Q5.5 | G+C | Chọn trận cân bằng vàng + conditional logit, bỏ logistic thường |
| 7 | Q5 – hiệu quả vàng → sát thương | Q5.6 | G+C | Kruskal–Wallis + OLS có SE cụm; phân biệt ý nghĩa thống kê và thực tế |
| 8 | Q5 – theo rank, độ vững (D4, D6) | Q5.7–Q5.8 | G+C | Kết luận thận trọng vì kết quả p < 0.05 chỉ xuất hiện ở 1/4 ngưỡng |
| 9 | Q6 – `melt` vật phẩm, đổi phụ kiện | Q6.1, Q6.3 | G+C | Kiểm tra xu hướng trong từng vị trí; OR thô → có kiểm soát → thêm vàng |
| 10 | Q6 – Giày Bậc 3 | Q6.4 | G+C | Kiểm chứng luật Feats of Strength trên dữ liệu: 0/6,771 trận vi phạm |
| 11 | Q6 – cấu trúc AD/AP, phản ứng đối thủ | Q6.5 | G+C | Lệch AD = 0–1 tướng AP (chỉ 61 đội có 0 AP) |
| 12 | Q6 – độ vững, diễn giải biến vàng (D6) | Q6.6–Q6.7 | G+C | Tương tác lệch AD × giày giáp chỉ là bằng chứng phụ vì không vững |
| 13 | Biểu đồ (8 hình) | Q5, Q6 | G+C | Chọn dạng biểu đồ, kiểm tra số trên hình khớp với bảng |
| 14 | Tổng hợp nhật ký sử dụng LLM | `LLM_USAGE.md` | G | Rà soát đối chiếu danh mục các lần đã hỏi, tự gán nhãn `G`/`G+C` và chỉnh khớp thực tế |

### 3.3. Chi tiết từng lần sử dụng

#### Lần 1 — Hiểu yêu cầu đề cương và lên khung notebook · Mức dùng: G

* **Phát hỏi (tóm tắt):** Với Q5 và Q6 trong kế hoạch sprint, mục 3.3 và 3.4 của đề cương cần có những phần nào? Tiêu chí D1–D6 nên đáp ứng ở đâu trong mỗi câu? Nên tách phần code dùng lại ra file riêng như thế nào?
* **Claude hướng dẫn:** Giải thích mỗi câu cần đủ ba phần (tiền xử lý có báo cáo số dòng, phân tích có nêu lý do chọn phương pháp, kết quả có ít nhất 2 biểu đồ và trả lời bằng con số), cách ánh xạ D1–D6 vào từng bước, và gợi ý đưa các hàm dùng lại sang `src/phat_utils.py` để notebook gọn và cả nhóm dùng được.
* **Phát đã dùng / sửa:** Đối chiếu với kế hoạch sprint và đề cương, chốt mục lục notebook (Q5.1–Q5.9, Q6.1–Q6.7) và bảng tiêu chí chiều sâu ở đầu mỗi câu.

#### Lần 2 — Làm sạch dữ liệu dùng chung (mục 1.1) · Mức dùng: G+C

* **Phát hỏi:** Các bất thường mà EDA của nhóm đã tìm ra (trận < 15 phút, ô `Item_0`, `position = Invalid`, `gold_spent > 2×gold_earned`, đội tranh lane) nên xóa hay giữ? In số dòng sau mỗi bước sao cho gọn?
* **Claude hướng dẫn:** Nêu nguyên tắc "chỉ xóa khi có lý do rõ ràng, còn lại gắn cờ để kiểm tra ở D6"; giải thích cách sửa nhãn `Invalid` bằng vị trí còn trống của đội (khi 4 đồng đội đã đủ 4 vị trí còn lại thì nhãn đúng là duy nhất); đưa code mẫu cho lớp ghi số dòng (`RowLog`) và hàm `clean_common`.
* **Phát đã dùng / sửa:** Chọn chỉ bỏ 59 trận < 15 phút ở phân tích chính, các bất thường khác chỉ gắn cờ. Chạy và đối chiếu: 68,300 → 67,710 dòng (6,830 → 6,771 trận); 3 nhãn `Invalid` được gán lại thành Yuumi → SUPPORT, Volibear → TOP, Lulu → SUPPORT, khớp với EDA của nhóm; 39,905 ô trống, trong đó 28 ô ở `item6`. Khi kiểm tra cột hằng số thấy `platform_id` có 83 trận `EUW1` nên giữ cột này và đưa vào kiểm tra độ vững.

#### Lần 3 — Ghép dữ liệu ngoài Riot Data Dragon (mục 1.2, D1) · Mức dùng: G+C

* **Phát hỏi:** Dữ liệu chỉ có tên/ID tướng và tên vật phẩm; làm sao biết tướng gây sát thương vật lý hay phép, và món nào là Giày Bậc 3?
* **Claude hướng dẫn:** Giới thiệu Riot Data Dragon (`champion.json`, `item.json`), khóa ghép `champion_id ↔ key` và tên vật phẩm ↔ `name`, gợi ý dùng bản 15.3.1 vì patch 15.3 chiếm 92% dữ liệu. Đưa hai cách phân loại AD/AP: theo `info.attack` / `info.magic` của Data Dragon, hoặc theo build cuối trận (`final_abilityPower`). Đề xuất suy danh sách Giày Bậc 3 từ cây nâng cấp (`from` / `into`, phí nâng cấp 750 vàng) thay vì gõ tay; đưa code mẫu đọc JSON và hàm `tier3_boot_names`.
* **Phát đã dùng / sửa:** Chọn phân loại theo Data Dragon làm định nghĩa chính vì đó là thông tin **biết trước trận**; phân loại theo build cuối trận chỉ dùng để đối chứng ở D6. Với 7 tướng có `attack = magic` thì dùng tag chính. Kiểm tra: 170/170 tướng khớp ở cả hai phía, 213/213 vật phẩm trong dữ liệu khớp Data Dragon, suy ra đúng 7 món Giày Bậc 3.

#### Lần 4 — Bảng cấp đội–trận và ghép cặp đối thủ (mục 1.3, D2) · Mức dùng: G+C

* **Phát hỏi:** Q5 và Q6 hỏi về đội; có phân tích thẳng trên bảng người chơi (1 dòng = 1 người) được không?
* **Claude hướng dẫn:** Giải thích lỗi *pseudoreplication* (mỗi kết quả thắng/thua bị đếm 5 lần, CI hẹp giả tạo) và việc hai đội trong cùng trận phụ thuộc nhau, nên phải dùng bootstrap theo cụm trận, conditional logit hoặc sai số chuẩn cụm theo `game_id`. Đưa code mẫu gom 5 người thành 1 dòng đội và tự ghép bảng (self-merge) để thêm các cột `opp_*` của đối thủ.
* **Phát đã dùng / sửa:** Chạy các kiểm tra toàn vẹn: mỗi đội đúng 5 người, mỗi trận đúng 1 đội thắng, tỷ trọng vàng của mỗi đội cộng lại bằng 1. Đối chiếu: 13,542 đội–trận, tỷ lệ thắng Đội Xanh sau khi lọc 51.85% (gần với 51.87% trong EDA trước khi lọc).

#### Lần 5 — Q5: định nghĩa biến phân bổ vàng (Q5.1, D3) · Mức dùng: G

* **Phát hỏi:** "Chiến thuật phân bổ vàng" đo bằng con số nào cho mỗi đội? Hiệu quả chuyển hóa vàng thành sát thương đo thế nào?
* **Claude hướng dẫn:** Giải thích hệ số Gini cho 5 người (0 = chia đều, tối đa 0.8 khi một người giữ toàn bộ vàng) và Top-2 share; hiệu quả $\text{DPG} = \sum \texttt{damage\_to\_champ} / G_t$; lợi thế vàng $L$ nên tính theo tỷ lệ phần trăm vì tổng vàng tăng theo thời lượng; chuẩn hóa $z$ để đọc hệ số theo "+1 độ lệch chuẩn".
* **Phát đã dùng / sửa:** Chọn Gini làm thước đo chính, Top-2 share làm thước đo thứ hai cho D6. Kiểm tra: Spearman(Gini, Top-2) = 0.95; Gini median 0.091 (IQR 0.075 – 0.108), tức các đội chỉ dao động trong một dải hẹp.

#### Lần 6 — Q5: kiểm soát lợi thế vàng (Q5.4–Q5.5, D4, D5) · Mức dùng: G+C

* **Phát hỏi:** Số liệu thô cho thấy đội dồn vàng nhất thắng nhiều hơn đội chia đều nhất khoảng 6 điểm %; có kết luận được không? Kiểm soát lợi thế vàng thế nào khi nó gần như quyết định thắng thua?
* **Claude hướng dẫn:** Giải thích $L$ vừa là biến nhiễu vừa gần như là kết quả (lệch quá 2% thì tỷ lệ thắng ≥ 98% hoặc ≤ 2%), nên hồi quy logistic thông thường dễ gặp tách biệt hoàn toàn (*quasi-separation*). Đưa ba phương án: (a) logistic thường có thêm $L$; (b) so sánh trong các trận cân bằng vàng $|L| < 2\%$ bằng kiểm định cặp + Wilson CI; (c) conditional logit theo trận, trong đó các biến cấp trận (thời lượng, rank, patch) tự triệt tiêu. Đưa code mẫu `ConditionalLogit` của `statsmodels` và hàm bootstrap theo cụm.
* **Phát đã dùng / sửa:** Chọn (b) và (c), bỏ (a). Đối chiếu: số thô Q4 53.4% so với Q1 47.4%; trong 441 trận cân bằng, đội dồn vàng hơn thắng 52.8% [48.2 – 57.4%], $p = 0.25$; conditional logit OR = 1.11 [0.96 – 1.28]. Tự viết nhận xét: chưa đủ bằng chứng để nói dồn vàng giúp thắng.

#### Lần 7 — Q5: hiệu quả chuyển hóa vàng → sát thương (Q5.6) · Mức dùng: G+C

* **Phát hỏi:** So DPG giữa 4 nhóm Gini nên dùng kiểm định gì? Vì sao toàn mẫu thì không tương quan, nhưng khi giữ cố định thời lượng thì quan hệ lại âm?
* **Claude hướng dẫn:** Giải thích nên dùng Kruskal–Wallis vì DPG lệch phải (đúng với khuyến nghị dùng kiểm định phi tham số trong EDA của nhóm) kèm cỡ hiệu ứng $\varepsilon^2$; giải thích hiện tượng giống nghịch lý Simpson do thời lượng tác động lên cả Gini lẫn DPG; đưa code mẫu OLS có sai số chuẩn cụm theo trận.
* **Phát đã dùng / sửa:** Đối chiếu: Spearman $\rho = 0.002$, Kruskal–Wallis $H = 0.93$ ($p = 0.82$); OLS có kiểm soát $\beta = -0.0137$ [−0.0182; −0.0092], chỉ −0.7% so với DPG trung bình. Tự viết nhận xét phân biệt "có ý nghĩa thống kê" với "đáng kể về thực tế".

#### Lần 8 — Q5: khác biệt theo rank và kiểm tra độ vững (Q5.7–Q5.8, D4, D6) · Mức dùng: G+C

* **Phát hỏi:** Nên thử những biến thể nào cho D6? Nếu chỉ một ngưỡng cho $p < 0.05$ thì có kết luận được không?
* **Claude hướng dẫn:** Đề xuất các biến thể: đổi thước đo (Gini ↔ Top-2), đổi ngưỡng cân bằng (1/2/3/5%), giữ trận < 15 phút, bỏ trận bất thường vàng / đội tranh lane / trận EUW. Giải thích vấn đề đa kiểm định và hiệu chỉnh Bonferroni ($0.0143 \times 4 \approx 0.057$); giải thích cách tách phần khoảng cách DPG giữa các rank do trận ở rank cao ngắn hơn.
* **Phát đã dùng / sửa:** Chọn bộ biến thể để chạy lại. Dựa vào giải thích đa kiểm định, viết kết luận thận trọng: không khẳng định dồn vàng giúp thắng. Đối chiếu: khoảng 73% khoảng cách DPG giữa Master+ và ≤ Gold đến từ thời lượng.

#### Lần 9 — Q6: `melt` vật phẩm và đổi phụ kiện `item6` (Q6.1, Q6.3, D2, D4, D5) · Mức dùng: G+C

* **Phát hỏi:** Làm sao đếm từng loại giày từ 6 ô trang bị? Kiểm định "tỷ lệ đổi phụ kiện tăng theo rank" thế nào khi Support gần như luôn đổi?
* **Claude hướng dẫn:** Giải thích `melt` 6 cột `item0–item5` thành bảng dài và kiểm tra chéo với cờ ở bảng rộng; Wilson CI cho các nhóm nhỏ (Iron/Bronze); kiểm định xu hướng Cochran–Armitage; kiểm soát vị trí bằng cách kiểm tra xu hướng trong từng vị trí và dùng logit có SE cụm; trình bày OR theo ba nấc: thô → có kiểm soát → thêm vàng cá nhân.
* **Phát đã dùng / sửa:** Đối chiếu: tỷ lệ đổi phụ kiện 38.4% (Iron/Bronze) → 77.7% (Challenger), $z = 42.4$; xu hướng đúng ở cả 5 vị trí; OR = 1.52 [1.49 – 1.54] cho mỗi bậc rank. Liên hệ với thắng: OR thô 1.13 → 0.99 khi thêm vàng cá nhân. Tự viết nhận xét về giới hạn "vàng có thể là kênh trung gian".

#### Lần 10 — Q6: Giày Bậc 3 (Q6.4) · Mức dùng: G+C

* **Phát hỏi:** Vì sao đội có Giày Bậc 3 thắng tới khoảng 73%? Món giày mạnh thật, hay chỉ là "đội giàu mới mua được"?
* **Claude hướng dẫn:** Giải thích cơ chế Feats of Strength của Season 15 (chỉ đội thắng Feats mới được trả 750 vàng để nâng giày lên Bậc 3), dẫn nguồn Riot Dev blog và Leaguepedia. Đề xuất kiểm chứng luật ngay trên dữ liệu (không trận nào có cả hai đội cùng sở hữu Giày Bậc 3), kiểm tra quan hệ liều–đáp ứng bằng $\chi^2$, phân tầng theo thời lượng và rank, so sánh trong các trận cân bằng vàng.
* **Phát đã dùng / sửa:** Chạy kiểm chứng: 0/6,771 trận có hai đội cùng sở hữu Giày Bậc 3; đội có giày thắng 73.5% [72.3 – 74.6%] nhưng không có liều–đáp ứng ($\chi^2 = 2.57$, $p = 0.63$), lợi thế giảm dần theo thời lượng và về đúng 50.0% trong 714 trận cân bằng vàng. Tự viết nhận xét: Giày Bậc 3 là dấu vết của việc thắng Feats, khác với giả định ban đầu trong kế hoạch sprint (chỉ là bẫy "giàu mới mua được").

#### Lần 11 — Q6: cấu trúc sát thương AD/AP và phản ứng của đối thủ (Q6.5) · Mức dùng: G+C

* **Phát hỏi:** Định nghĩa "đội hình lệch AD" thế nào? Đo việc đối thủ lên giày khắc chế và ảnh hưởng của nó tới thắng thua ra sao?
* **Claude hướng dẫn:** Đưa hai định nghĩa: chặt (0 tướng AP) và nới (0–1 tướng AP). Đề xuất hồi quy Poisson cho số giày giáp / kháng phép của đối thủ, có kiểm soát đội hình của chính đối thủ; conditional logit theo trận với tương tác "lệch AD × đối thủ có ≥ 2 giày giáp"; đưa code mẫu cho hai mô hình này.
* **Phát đã dùng / sửa:** Chọn định nghĩa 0–1 AP làm chính vì chỉ 61 đội có 0 AP (quá ít để ước lượng), định nghĩa chặt để ở D6. Đối chiếu: mỗi tướng AP thêm làm số giày giáp của đối thủ còn × 0.60 [0.59 – 0.62]; lệch AD OR = 0.90 [0.81 – 1.01], $p = 0.068$. Tự viết nhận xét: lên giày giáp là phản ứng theo thế trận, không phải "lá bài" lật ngược trận đấu.

#### Lần 12 — Q6: kiểm tra độ vững và cách diễn giải biến vàng (Q6.6–Q6.7, D6) · Mức dùng: G+C

* **Phát hỏi:** Kiểm soát vàng cuối trận có làm che mất tác dụng thật của món đồ không? Nên thử những biến thể nào cho D6?
* **Claude hướng dẫn:** Giải thích khác biệt giữa biến nhiễu và biến trung gian (*mediator*), khuyên báo cáo song song ước lượng có và không có vàng, và chỉ gọi là "liên hệ có kiểm soát", không phải nhân quả. Gợi ý các biến thể: AD/AP theo Data Dragon so với theo build cuối trận, 0 AP so với 0–1 AP, giữ/bỏ đội tranh lane, trận < 15 phút, 28 ô `item6` trống.
* **Phát đã dùng / sửa:** Chọn bộ biến thể và xếp kết quả thành ba nhóm "rất vững / vững về hướng / không vững". Quyết định chỉ dùng tương tác "lệch AD × giày giáp" làm bằng chứng phụ vì nó mất ý nghĩa khi đổi định nghĩa. Tự viết lại phần hạn chế của Q6.

#### Lần 13 — Biểu đồ cho Q5, Q6 · Mức dùng: G+C

* **Phát hỏi:** Biểu đồ cần những gì để đạt yêu cầu của đề cương? Vẽ thanh lỗi CI và forest plot tổng hợp OR thế nào?
* **Claude hướng dẫn:** Nhắc yêu cầu (tiêu đề, nhãn trục, đơn vị, chú giải, ghi chú cỡ mẫu), gợi ý dạng biểu đồ cho từng loại kết quả, giải thích cách vẽ thanh lỗi CI và forest plot; đưa code mẫu cho hàm `set_plot_style` và `save_fig`.
* **Phát đã dùng / sửa:** Chọn dạng biểu đồ cho từng kết quả trong các gợi ý; kiểm tra số trên hình khớp với bảng kết quả; lưu 8 hình (`q5_fig1`–`q5_fig4`, `q6_fig1`–`q6_fig4`) vào `figures/` để dùng cho slide.

#### Lần 14 — Tổng hợp nhật ký sử dụng LLM (phần của Phát) · Mức dùng: G

* **Phát hỏi:** Rà soát lại danh mục các chủ đề đã trao đổi với Claude xuyên suốt quá trình làm Q5 và Q6 để bảo đảm không bỏ sót lần hỗ trợ đáng kể nào khi lập nhật ký.
* **Claude hướng dẫn:** Liệt kê lại các chủ đề kỹ thuật chính đã giải đáp và gợi ý phân biệt rõ mức độ hỗ trợ (`G` vs `G+C`) cùng phần kiểm chứng đi kèm cho từng bước.
* **Phát đã dùng / sửa:** Tự rà soát từng mục đối chiếu với notebook `02c_analysis_phat.ipynb` và `src/phat_utils.py`, tự gán nhãn `G` / `G+C` và chỉnh lại câu chữ cho khớp thực tế trước khi gộp vào file chung của nhóm.

### 3.4. Cách Phát kiểm chứng câu trả lời của Claude

* Chạy lại toàn bộ notebook (*Restart & Run All*) và đối chiếu số dòng, số trận sau mỗi bước làm sạch với bảng `RowLog` và với EDA của nhóm.
* Dùng các phép kiểm tra toàn vẹn trong notebook: mỗi đội 5 người, mỗi trận đúng 1 đội thắng, tỷ trọng vàng mỗi đội cộng lại bằng 1, cờ `has_t3` ở bảng rộng khớp bảng dài.
* Kiểm tra ghép bảng ngoài ở cả hai phía (tướng và vật phẩm không khớp đều bằng 0) trước khi dùng nhãn AD/AP và danh sách Giày Bậc 3.
* Không dùng ngay một giải thích về luật chơi của Claude mà kiểm chứng lại trên dữ liệu (luật Feats of Strength: 0/6,771 trận vi phạm).
* Với mỗi kết luận, chạy lại dưới nhiều cấu hình ở D6 và chỉ giữ những kết luận vững; các kết quả không vững được ghi rõ trong phần nhận xét.

---

*Ghi chú chung: Toàn bộ phần nhận xét số liệu, kết luận nghiên cứu và bài phản tư cá nhân (`3.5.4`) trong các notebook do chính từng thành viên tự viết; mỗi thành viên chịu trách nhiệm giải thích từng dòng code, phép kiểm định và kết quả thuộc phần mình phụ trách trong buổi vấn đáp cá nhân.*
