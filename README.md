# CSC17104 – Final Project: Phân tích Dữ liệu Đấu Xếp hạng Liên Minh Huyền Thoại Mùa 15 (EUN)

Đồ án cuối kỳ môn **Lập trình cho Khoa học Dữ liệu (CSC17104)** – Khoa Công nghệ Thông tin, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM (`fit@hcmus`).

- **Repository GitHub:** https://github.com/24122014-nddat/OpenthedoorForDataScience

---

## 1. Thành viên nhóm & Phân công công việc (Ownership)

| STT | Họ và Tên | MSSV | Vai trò & Nhiệm vụ chính | Câu hỏi sở hữu |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **Nguyễn Duy Đạt** | `24122014` | **Trưởng nhóm:** Thiết lập repo, kiến trúc `src/preprocessing.py` & `src/visualization.py`, Mục 3.1, tổng hợp `01_collection_exploration.ipynb`, Mục 3.5 & kiểm thử tái lập. | **Q1** (Mục tiêu lớn) & **Q2** (Chân dung & Thiên kiến MVP) |
| 2 | **Nguyễn Đức Tài** | `24122051` | EDA nhóm cột số & ngoại lai (`01_numeric_exploration.ipynb`), phân tích kèo đối đầu cùng vị trí & bài toán Machine Learning tiền trận (`03_ml_question.ipynb`). | **Q3** (Kèo đối đầu lane) & **Q4-ML** (Pre-game Win Prediction) |
| 3 | **Trần Đình Tấn Phát** | `24122046` | EDA nhóm cột phân loại, Rank, Mastery, Tướng & Mục tiêu (`01_non_numeric_exploration.ipynb`), phát hiện bằng chứng `mastery_lastPlayTime` sau trận, `src/phat_utils.py`. | **Q5** (Phân bổ vàng đội) & **Q6** (Cấu trúc AD/AP & Vật phẩm) |

---

## 2. Bộ dữ liệu, Nguồn gốc & Khai báo công việc liên quan

* **Tên bộ dữ liệu:** *League of Legends Ranked Match Data – Season 15 (EUN)* (`68,300` dòng $\times$ `69` cột, `6,830` trận đấu 5v5, `13,660` đội–trận, ghi nhận từ `10/01/2025` đến `20/02/2025` UTC qua các bản cập nhật `15.1`–`15.4`).
* **Nguồn gốc:** [Kaggle Datasets – *League of Legends Ranked Match Data – Season 15 (EUN)*](https://www.kaggle.com/datasets/jakubkrasuski/league-of-legends-ranked-match-data-season-15) (tác giả: `jakubkrasuski`), được thu thập thông qua **Riot Games Developer API** (`Match-V5`, `Summoner-V4`, `League-V4`).
* **Dữ liệu kết hợp bổ sung (D1):** Bộ metadata chính thức từ **Riot Data Dragon** Season 15 (`champion.json` & `item.json`, bản `15.3.1` / `15.4.1`) được lưu cục bộ trong `data/external/` và `src/data/` để tái lập offline.
* **Giấy phép:** Phục vụ mục đích giáo dục và nghiên cứu phi thương mại theo chính sách *Riot Games Legal Jibber Jabber Policy* và giấy phép cộng đồng Kaggle (CC BY 4.0 / ODbL).
* **Khai báo công việc đã có sẵn (Related Public Notebooks):**
  * Trên Kaggle có một số notebook phân tích dữ liệu LoL tập trung vào thống kê mô tả tỷ lệ chọn/thắng đơn lẻ từng tướng hoặc dùng các biến hậu trận (`gold_earned`, `kills`, `team_towerKills`) để huấn luyện mô hình phân lớp dự đoán thắng/thua.
  * **Điểm khác biệt của nhóm:** (1) Tách bạch hoàn toàn biến hậu trận và biến tài khoản ghi nhận sau trận (`99.19%` `mastery_lastPlayTime > match_end`) khỏi bài toán ML lúc `00:00`; (2) Áp dụng đầy đủ **6/6 tiêu chí chiều sâu D1–D6** (ghép Data Dragon, ghép cặp theo trận/đội, biến phái sinh Gini/MVP/Counter Effect, kiểm soát biến gây nhiễu thời lượng & tổng vàng, Bootstrap CI, hiệu chỉnh đa kiểm định FDR và kiểm tra tính vững D6).

---

## 3. Danh sách 6 câu hỏi & Các phát hiện chính (Key Findings)

### Danh sách 6 câu hỏi nghiên cứu
1. **Q1 (Đạt – Non-ML):** Ảnh hưởng của chênh lệch mục tiêu lớn ($\Delta$ Trụ, $\Delta$ Rồng, $\Delta$ Baron, $\Delta$ Sứ Giả) lên xác suất thắng của Đội Xanh theo thời lượng trận và bậc Rank (**D2–D6**).
2. **Q2 (Đạt – Non-ML):** Chân dung & "Thiên kiến MVP" theo vị trí và lớp tướng qua các bậc Rank, và sự dịch chuyển khi chuẩn hóa theo vai trò (**D1–D6**).
3. **Q3 (Tài – Non-ML):** Các kèo đối đầu tướng cùng vị trí có tỷ lệ thắng lệch khỏi mức ngang tài một cách đáng tin cậy sau khi trừ lợi thế Đội Xanh, sức mạnh riêng của tướng và hiệu chỉnh đa kiểm định FDR (**D2–D6**).
4. **Q4 (Tài – ML):** Chỉ dùng thông tin lúc `00:00` (10 tướng và thuộc tính Data Dragon), mô hình ML dự đoán xác suất Đội Xanh thắng tốt hơn baseline bao nhiêu trên tập kiểm tra theo thời gian, và mô hình phi tuyến có vượt mô hình tuyến tính không (**ML 1–6, D1**).
5. **Q5 (Phát – Non-ML):** Mức độ tập trung vàng nội bộ đội (Gini, Top-2 share) liên hệ thế nào với hiệu quả chuyển hóa vàng thành sát thương (DPG) và khả năng thắng sau khi kiểm soát chênh lệch tổng vàng, thời lượng & Rank (**D2–D6**).
6. **Q6 (Phát – Non-ML):** Cấu trúc sát thương AD/AP liên hệ thế nào với giày kháng của đối thủ & kết quả trận; xu hướng đổi phụ kiện `item6` theo Rank và mối liên hệ giữa Giày Bậc 3 Season 15 với tỷ lệ thắng theo thời lượng trận (**D1–D6**).

### 5 Phát hiện chính (Key Findings)
1. **Chọn tướng lúc `00:00` hầu như không dự báo được thắng/thua (Q3 & Q4-ML):** `0/281` kèo đối đầu ($n \ge 20$) vượt qua hiệu chỉnh FDR về tỷ lệ thắng (hiệu ứng thắng giữa Rank thấp–cao $\rho = -0.01$); mô hình ML chỉ dùng đội hình lúc `00:00` (`LR | FS1`) đạt **`AUC = 0.530 [0.499, 0.562]`** (chứa `0.5`) trên tập Test theo thời gian, trong khi thêm chênh lệch Rank nâng `AUC` lên **`0.701`**.
2. **Giày Bậc 3 Season 15 là "dấu vết lợi thế đầu trận" chứ không tự tạo thắng lợi & Quy luật đổi Phụ kiện `item6` (Q6):** Đội sở hữu Giày Bậc 3 thắng `73.5%` (`OR = 2.76`), nhưng không có hiệu ứng liều–đáp ứng theo số người mua (`1` người `74.7%` vs `5` người `71.0%`, $p = 0.63$), lợi thế giảm từ `94.5%` (`20–25p`) xuống `55.0%` (`>40p`) và về đúng **`50.0% [46.3%, 53.7%]`** (`OR = 0.99`) khi cân bằng vàng (`|L| < 3%`, `714` trận). Đổi phụ kiện `item6` tăng đơn điệu từ `38.4%` (Iron/Bronze) lên `77.7%` (Challenger) (`OR = 1.52`/bậc rank), nhưng co về `OR = 0.99` sau khi kiểm soát vàng. Đội lệch AD khiến đối thủ mua nhiều giày giáp hơn (`1.22` vs `0.72`), với bất lợi biên `OR = 0.90 [0.81, 1.01]`.
3. **Baron suy giảm sức mạnh ở Late game & Sứ Giả tác động qua Trụ (Q1):** Mỗi `+1` Baron cho `OR = 4.87` (`[4.39, 5.40]`), đạt `OR = 9.19` ở Mid `25–35` phút nhưng giảm còn `OR = 2.24` ở Late `>35` phút. Khi kiểm soát `delta_tower` (`OR = 2.69`), `delta_riftHerald` đảo từ `1.83` xuống `0.70`.
4. **Thiên kiến MVP nghiêng về Jungle/ADC/Mid và được giảm nửa bằng Role Z-score (Q2):** Công thức thiên sát thương trao `70.49%` MVP cho Jungle (`27.03%`), Bottom (`22.68%`), Middle (`20.78%`) ($\chi^2 = 378.23, V = 0.119$); chuẩn hóa Z-score theo vai trò giảm $V$ còn `0.062` và nâng Top từ `14.30%` lên `22.00%`.
5. **"Dồn vàng nuôi carry" không tạo khác biệt rõ rệt khi cân bằng vàng đội (Q5):** Chênh lệch thắng thô Q4–Q1 là `+6.0%`, thu hẹp còn `+2.7%` trong `441` trận cân bằng vàng (`52.8%`, `95% CI [48.2%, 57.4%]`, Conditional Logit `OR = 1.11, p = 0.17`), và tăng Gini làm giảm nhẹ DPG chỉ `0.73%`/SD.

---

## 4. Cấu trúc Repository & Hướng dẫn chạy dự án

```text
FinalProject/
├── README.md
├── environment.yml
├── LLM_USAGE.md
├── data/
│   ├── external/                       # Cache Riot Data Dragon JSON
│   ├── processed/                      # Không commit file dữ liệu lớn
│   └── raw/                            # Đặt CSV gốc tại đây (không commit lên Git)
├── src/
│   ├── __init__.py
│   ├── fetch_ddragon.py                # Script tải metadata Data Dragon 15.4.1
│   ├── data/                           # Bảng tra cứu nhẹ ddragon_champions.csv & ddragon_items.csv
│   ├── preprocessing.py                # Làm sạch & biến đổi dùng chung cho Q1, Q2
│   ├── phat_utils.py                   # Tiện ích làm sạch, Data Dragon & thống kê cho Q5, Q6
│   └── visualization.py                # Hàm vẽ chuẩn học thuật dùng chung
├── notebooks/
│   ├── 01_collection_exploration.ipynb # Tổng hợp Mục 3.1 & 3.2 (6 cụm cột trọng tâm)
│   ├── 01_numeric_exploration.ipynb    # EDA chi tiết nhóm cột số (Tài)
│   ├── 01_non_numeric_exploration.ipynb# EDA chi tiết Rank, Mastery, Tướng & Mục tiêu (Phát)
│   ├── 02a_analysis_dat_q1_q2.ipynb    # Phân tích Q1 & Q2 (Đạt)
│   ├── 02b_analysis_tai_Q3.ipynb       # Phân tích Q3 (Tài)
│   ├── 02c_analysis_phat.ipynb         # Phân tích Q5 & Q6 (Phát)
│   ├── 03_ml_question.ipynb            # Phân tích Machine Learning Q4 (Tài)
│   └── 04_summary_reflection.ipynb     # Tổng kết Mục 3.5 & Phản tư cá nhân
└── slides.pdf                          # Slide thuyết trình 15 phút (27 trang)
```

### Các bước thiết lập và chạy lại dự án từ đầu
1. **Tạo và kích hoạt môi trường Conda:**
   ```bash
   conda env create -f environment.yml
   conda activate lol_ds_project
   ```
2. **Chuẩn bị dữ liệu thô:** Tải file `League of Legends Ranked Match Data  Season 15 (EUN).csv` từ [Kaggle](https://www.kaggle.com/datasets/jakubkrasuski/league-of-legends-ranked-match-data-season-15) và đặt vào đúng thư mục `data/raw/`.
3. **Chạy các notebooks theo đúng thứ tự:**
   1. `notebooks/01_collection_exploration.ipynb` (Mục 3.1 & 3.2 tổng hợp; tham khảo chi tiết tại `01_numeric_exploration.ipynb` và `01_non_numeric_exploration.ipynb`).
   2. `notebooks/02a_analysis_dat_q1_q2.ipynb` (Q1 & Q2), `notebooks/02b_analysis_tai_Q3.ipynb` (Q3), `notebooks/02c_analysis_phat.ipynb` (Q5 & Q6).
   3. `notebooks/03_ml_question.ipynb` (Q4 Machine Learning).
   4. `notebooks/04_summary_reflection.ipynb` (Mục 3.5 Tổng kết & Phản tư).
