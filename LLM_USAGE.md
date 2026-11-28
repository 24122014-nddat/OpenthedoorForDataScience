# NHẬT KÝ SỬ DỤNG CÔNG CỤ LLM (LLM_USAGE.md)
## MÔN: LẬP TRÌNH CHO KHOA HỌC DỮ LIỆU (CSC17104) - HCMUS
**Đồ án:** Phân tích Dữ liệu Đấu Xếp hạng LMHT Mùa 15 (EUN)

Theo quy chế học thuật của môn học (Mục 6 – *Academic integrity and use of LLMs*):
- Công cụ LLM được sử dụng đóng vai trò **Gia sư (Tutor)**: giải thích khái niệm thống kê, gợi ý cấu trúc module hóa code, hỗ trợ tra cứu cú pháp thư viện (`pandas`, `statsmodels`, `matplotlib`, `scikit-learn`) và gỡ lỗi kỹ thuật.
- Nhóm tự kiểm tra, thực thi toàn bộ mã nguồn trên dữ liệu thực tế, tự đối chiếu số liệu và chịu trách nhiệm giải thích từng dòng code/phương pháp trong buổi vấn đáp cá nhân.

---

### BẢNG THEO DÕI SỬ DỤNG LLM CỦA NHÓM

| STT | Thời gian | Thành viên | Công cụ sử dụng | Mục đích / Câu hỏi hỗ trợ (Prompt tóm tắt) | Cách tiếp nhận, kiểm chứng & chỉnh sửa của thành viên |
| :---: | :---: | :---: | :--- | :--- | :--- |
| 1 | 02/11/2026 | Cả nhóm | Antigravity (Gemini) | Tham vấn cấu trúc phân chia công việc theo 5 giai đoạn trong đề cương môn học và cách phân nhóm 69 cột dữ liệu cho Tuần 1. | Nhóm đối chiếu đề cương, phân công rõ người phụ trách cột số (`01_numeric_exploration.ipynb`) và cột phân loại/mục tiêu (`01_non_numeric_exploration.ipynb`). |
| 2 | 09/11/2026 | Đạt (TV1) | Antigravity (Gemini) | Hỏi cách cấu hình `.gitignore` chặn file CSV dung lượng lớn, chuẩn hóa `environment.yml` và khung Notebook `01_collection_exploration.ipynb`. | Đã kiểm chứng `git status` không theo dõi file 31 MB, tự chỉnh sửa lại số liệu chính xác (`59` trận `<15p`, `99.19%` `mastery_lastPlayTime` sau trận) sau khi ghép EDA của Tài và Phát. |
| 3 | 22/11/2026 | Đạt (TV1) | Antigravity (Gemini) | Tham vấn cách hoàn thiện câu hỏi đạt chuẩn tiêu chí D1–D6 (đặc biệt cách tránh bẫy mẫu nhỏ, bẫy Data Leakage và cách thiết kế bài toán ML sạch dữ liệu). | Nhóm thảo luận chốt 6 câu hỏi chính thức (tách riêng 2 câu/người), thống nhất loại bỏ `mastery_*` và `solo_lp/wins/losses` khỏi câu ML sau khi kiểm chứng phát hiện EDA của Phát. |
| 4 | 24/11/2026 | Đạt (TV1) | Antigravity (Gemini) | Hỏi cách thiết kế module tái sử dụng trong `src/` (`preprocessing.py`, `visualization.py`), cách dùng `statsmodels.Logit` tính Odds Ratios, Bootstrap CI, Chi-square/Cramér's V và xử lý lỗi `Singular matrix` khi hồi quy riêng nhóm `< 25` phút. | Tự phát hiện nguyên nhân `Singular matrix` do `delta_baron == 0` ở trận `< 25` phút; tách riêng mô hình Neutral Objectives và All Objectives để giải thích hiệu ứng trung gian của Trụ; chạy `nbclient` xác minh toàn bộ kết quả trên `6,771` trận và `6,719` đội thắng chuẩn. |
| 5 | 28/11/2026 | Đạt (TV1) | Antigravity (Gemini) | Hỗ trợ kiểm tra chéo tiêu chuẩn đề cương khi ghép nhánh `Phat` và `tai`, tổng hợp `01_collection_exploration.ipynb` (6 cụm cột), gỡ tracking CSV lớn, tạo khung `04_summary_reflection.ipynb` và `README.md`. | Đạt trực tiếp kiểm tra code của Tài & Phát, chạy lại toàn bộ các notebook bằng `nbclient` (`0` lỗi), đối chiếu từng con số thực tế từ các output trước khi merge lên `main`. |
| 6 | 28/11/2026 | Tài (TV2) | *(Tài tự điền nếu có)* | *(Tài tự bổ sung các câu hỏi đã trao đổi với LLM khi làm Q3 FDR/đối chứng Rank & Q4 Time-based Split + Permutation Importance).* | *(Tài tự ghi chú cách kiểm chứng và chỉnh sửa kết quả).* |
| 7 | 28/11/2026 | Phát (TV3) | *(Phát tự điền nếu có)* | *(Phát tự bổ sung các câu hỏi đã trao đổi với LLM khi làm Q5 Gini/Conditional Logit & Q6 Simpson's paradox/Data Dragon).* | *(Phát tự ghi chú cách kiểm chứng và chỉnh sửa kết quả).* |

---
*Ghi chú: Toàn bộ phần phân tích, nhận xét số liệu và bài phản tư cá nhân (`3.5.4`) trong các notebook do chính các thành viên tự viết và chịu trách nhiệm giải thích trong buổi vấn đáp cá nhân.*
