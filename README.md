# CPU Statistical Analysis — MT2013

Dự án bài tập lớn môn **Xác suất Thống kê (MT2013)** với đề tài **“Phân tích giá cả CPU dựa trên các thông số kỹ thuật sử dụng các phương pháp thống kê suy diễn”**.

> **Thông báo cho các thành viên:** Phần preprocessing đã có dữ liệu chung tại `data/processed/cleaned_cpu.csv`. Mỗi thành viên **tạo branch Git riêng**, **tạo notebook riêng** trong `notebooks/`, sau đó **push branch và mở Pull Request (PR)** để được review và merge. **Không push trực tiếp lên `main`.** Các bài toán có thể triển khai song song, không cần đợi EDA hoàn thành.

## 1. Cài đặt môi trường

Các lệnh dưới đây được chạy tại thư mục gốc của repository. Nên sử dụng môi trường ảo để dependency của dự án không ảnh hưởng đến các dự án Python khác.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Sau khi cài đặt, mở các notebook bằng JupyterLab:

```bash
python -m jupyter lab
```

Chọn kernel thuộc môi trường `.venv` trước khi chạy notebook. Để kiểm tra môi trường đã cài nhất quán, có thể dùng:

```bash
python -m pip check
```

### Quy tắc cập nhật dependency

- Mọi thư viện bên thứ ba mới được import hoặc được cài trực tiếp trong bất kỳ notebook nào đều phải được bổ sung vào `requirements.txt` trong cùng Pull Request.
- Nếu notebook có lệnh như `%pip install <package>`, vẫn phải cập nhật `requirements.txt`; không được xem lệnh cài trong notebook là cách thiết lập môi trường chính thức của dự án.
- Chỉ khai báo dependency trực tiếp mà code của dự án sử dụng. Các module thuộc thư viện chuẩn Python như `pathlib`, `re`, `sys`, `argparse` và `unittest` không cần thêm vào `requirements.txt`.
- Dùng tên package trên PyPI và khoảng phiên bản tương thích với định dạng hiện có trong `requirements.txt`; không sao chép toàn bộ kết quả `pip freeze` nếu chúng chỉ là dependency gián tiếp.
- Sau khi cập nhật dependency, tạo lại hoặc dùng một môi trường sạch, chạy `python -m pip install -r requirements.txt`, rồi chạy lại toàn bộ notebook liên quan để xác nhận không thiếu thư viện.

## 2. Cấu trúc thư mục

```text
CPU_Statistical_Analysis/
├── data/
│   ├── raw/
│   │   └── Intel_CPUs.csv                # Dữ liệu gốc (không sửa)
│   └── processed/
│       └── cleaned_cpu.csv             # Dữ liệu chung sau preprocessing
├── notebooks/
│   ├── 01_data_cleaning.ipynb           # Preprocessing
│   └── <task>_<member>.ipynb            # Notebook riêng của mỗi thành viên
├── report/                              # Bảng/biểu đồ phục vụ báo cáo
├── README.md
└── requirements.txt
```

## 3. Phân chia công việc

Mỗi người nhận phần việc được nhóm phân công và tạo **một notebook có tên riêng**, ví dụ:

| Phần việc | Ví dụ notebook | Ví dụ branch |
|---|---|---|
| Kiểm định một mẫu | `notebooks/one_sample_<member>.ipynb` | `feature/one-sample-<member>` |
| Kiểm định hai mẫu | `notebooks/two_sample_<member>.ipynb` | `feature/two-sample-<member>` |
| One-way ANOVA | `notebooks/anova_<member>.ipynb` | `feature/anova-<member>` |
| Multiple Linear Regression | `notebooks/regression_<member>.ipynb` | `feature/regression-<member>` |

`<member>` là tên GitHub hoặc tên viết thường, không dấu, không khoảng trắng (ví dụ `minh`, `bao`). Bảng trên là **quy ước đặt tên**, không phải phân công thành viên. Nếu một người làm nhiều bài toán, có thể tạo nhiều notebook trong branch của mình.

**Không cùng chỉnh sửa một notebook đang được người khác làm.**

## 4. Quy trình Git 

### Bước 1 — Cập nhật code mới nhất

Mở Terminal tại thư mục gốc repository:

```bash
git switch main
git pull --ff-only origin main
```

Chỉ tạo branch mới khi working tree không còn thay đổi chưa được xử lý; kiểm tra bằng `git status`. Nếu đang có thay đổi cá nhân, hãy commit vào branch cá nhân hoặc cất giữ chúng trước khi chuyển branch.

### Bước 2 — Tạo branch riêng

Ví dụ thành viên làm ANOVA:

```bash
git switch -c feature/anova-minh
```

**Không làm trực tiếp trên `main`.** Mỗi người chọn tên branch không trùng với người khác.

### Bước 3 — Tạo notebook của mình trong `notebooks/`

Ví dụ:

```text
notebooks/anova_minh.ipynb
```

Dùng `data/processed/cleaned_cpu.csv` làm đầu vào, chạy thử notebook và lưu kết quả trước khi commit. Không ghi đè dataset chung.

Ví dụ đọc dữ liệu trong notebook (chạy được khi mở Jupyter từ thư mục gốc hoặc từ `notebooks/`):

```python
from pathlib import Path
import pandas as pd

project_dir = Path.cwd()
if not (project_dir / "data" / "processed" / "cleaned_cpu.csv").exists():
    project_dir = project_dir.parent

data_path = project_dir / "data" / "processed" / "cleaned_cpu.csv"
df = pd.read_csv(data_path)
```

### Bước 4 — Kiểm tra và commit **chỉ các file mình làm**

```bash
git status
git add notebooks/anova_minh.ipynb
git commit -m "Add ANOVA analysis notebook"
```

Nếu có thêm biểu đồ hoặc bảng cần chia sẻ, chỉ `git add` đúng những file đầu ra có liên quan. **Không dùng `git add .` một cách máy móc** vì có thể vô tình stage dữ liệu, file tạm hoặc notebook của người khác.

### Bước 5 — Push branch lên GitHub

```bash
git push -u origin feature/anova-minh
```

### Bước 6 — Tạo Pull Request (PR) và merge vào `main`

1. Vào repository trên GitHub và chọn **Compare & pull request** (hoặc **New pull request**).
2. Chọn **base: `main`** và **compare: branch cá nhân** (ví dụ `feature/anova-minh`).
3. Ghi rõ bài toán, file đã tạo, phương pháp thực hiện, kết quả chính và cách chạy notebook.
4. Gửi link PR vào nhóm để một thành viên khác review.
5. Sau khi được review và xử lý xung đột (nếu có), **merge PR vào `main`** trên GitHub.

**Không chạy `git push origin main` để đưa thẳng phần việc của mình vào branch chung.**

## 5. Quy tắc dữ liệu và code chung


- **Chỉ dùng** `data/processed/cleaned_cpu.csv` làm dữ liệu đầu vào chung cho phân tích; không phụ thuộc vào output CSV của EDA.
- **Không tự ý sửa** `data/raw/Intel_CPUs.csv`, `data/processed/cleaned_cpu.csv`, `notebooks/01_data_cleaning.ipynb` hoặc `notebooks/data_loader.py`.
- **Không impute** `Recommended_Customer_Price`. Với từng phép kiểm định, chỉ lọc các dòng thiếu biến **thực sự cần cho phép kiểm định đó**.
- Giữ nguyên tên biến, đơn vị đo và nhóm phân loại theo tài liệu schema; không tự đổi ngưỡng `Lithography_Group` hay cách xác định `Product_Family`.
- Mỗi notebook phải tự thực hiện kiểm tra giả định, phương pháp thống kê, bảng/biểu đồ và kết luận phù hợp với bài toán; EDA chỉ là thông tin tham khảo, **không phải đầu vào bắt buộc**.
- Nếu phát hiện lỗi ở preprocessing hoặc cần thay đổi file dùng chung, **trao đổi với nhóm và mở PR riêng** thay vì tự ý chỉnh trong branch phân tích.

## 6. Checklist trước khi gửi Pull Request

- [ ] Đang làm trên **branch riêng**, không phải `main`.
- [ ] Notebook nằm trong `notebooks/` và **không trùng tên** với notebook người khác.
- [ ] Notebook chạy được từ đầu đến cuối bằng dữ liệu chung; không có đường dẫn tuyệt đối trên máy cá nhân.
- [ ] Đã xử lý dữ liệu thiếu theo đúng bài toán và không điền giá CPU bị thiếu.
- [ ] Nếu notebook sử dụng thư viện mới, `requirements.txt` đã được cập nhật và kiểm tra trong môi trường sạch.
- [ ] Đã push branch và gửi link PR để review trước khi merge.

## 7. Khi gặp xung đột (merge conflict)

Nếu phát sinh conflict khi tạo PR hoặc merge, cập nhật branch cá nhân từ `main`:

```bash
git fetch origin
git switch feature/anova-minh
git merge origin/main
```

Nếu có conflict, mở các file được Git báo xung đột, thống nhất phần cần giữ với người liên quan, sửa rồi commit kết quả merge. **Không dùng `git push --force` lên branch chung.** Nếu không chắc cách xử lý, gửi tình trạng `git status` và hỏi nhóm trước khi tiếp tục.

---

**Tóm tắt:** **Pull `main` → Tạo branch riêng → Tạo notebook riêng → Chạy kiểm tra → Commit → Push → Pull Request → Review → Merge.**
