# ungrafted-shampoo-lab

Mô phỏng cơ chế trạng thái optimizer như bộ nhớ chống quên, cảm hứng từ
*Optimizer State as Implicit Protection Against Catastrophic Forgetting*
([arXiv:2612.16785](https://arxiv.org/abs/2612.16785), nộp 10/12/2026).
Bài báo xét lại Shampoo dạng gốc: thống kê gradient ma trận được **cộng
dồn qua mọi bước** (không EMA) và bước tiền điều kiện được dùng nguyên
vẹn, không rescale cho khớp optimizer khác (**không grafting**) — gọi là
Ungrafted Shampoo. Phân tích bậc nhất của tác giả: thống kê tích luỹ nén
update dọc các hướng từng nhận nhiều năng lượng gradient, bảo vệ này
không yếu đi theo thời gian (EMA thì mất dần) mà cũng không đóng băng
hướng mới; trên MLP/ViT/ResNet/GPT-2, Ungrafted Shampoo quên ít hơn
Muon và AdamW nhất quán, và cả độ lớn update (scale) lẫn trọng số theo
hướng (geometry) đều đóng góp vào khả năng giữ kiến thức.

Đây là mô hình đồ chơi (numpy, không model thật), không tái lập số liệu
benchmark của bài báo. Một ma trận tham số W 24×24 học tuần tự các task
bậc hai `loss_t = ½·E‖(W−W*_t)x‖²`, `x ~ N(0, Σ_t)`, gradient chính xác
`G = (W−W*_t)Σ_t`. Mỗi task sống trên subspace đầu vào hạng 6; các task
chia sẻ một phần basis (overlap) và hệ số mục tiêu trên hướng chung luân
phiên dấu theo mức conflict, nên forgetting/plasticity đo chính xác được.
Mặc định: 4 task, overlap 0,5, conflict 1,0, 80 bước full-batch/task.
Forgetting = mức tăng loss task cũ trung bình tới cuối; plasticity = loss
task của chính nó ngay sau khi học, chuẩn hoá theo loss ban đầu (thấp =
học được nhiều). So sánh công bằng bằng đường Pareto forgetting–plasticity
quét learning rate, vì mỗi optimizer có thang bước rất khác nhau.
Optimizer: AdamW, Muon (trực giao hoá momentum), Shampoo EMA+grafting
(dạng thực dụng), Ungrafted Shampoo (sum, không graft), và các ablation
tách cơ chế: sum+grafted (chỉ geometry), scale-only (hướng gradient thô,
norm khớp bước ungrafted), EMA không graft, reset thống kê mỗi task,
đóng băng thống kê sau task đầu.

## Phát hiện chính

- **Ungrafted Shampoo thắng Pareto, nhưng biên thắng vừa phải.** Ở
  plasticity 0,25 (nội suy đường quét lr): forgetting của shampoo_sum
  1,541 so với scale-only 1,753, sum+grafted 1,788, EMA-ungrafted 1,811,
  Muon 1,871, Shampoo EMA+graft 1,939, AdamW 1,966, SGD 2,075. Tức ở cùng
  mức học task mới, ungrafted quên ít hơn AdamW ~22% — thật, nhưng không
  phải bậc độ lớn, và mọi optimizer đều nằm trên cùng một họ đường cong
  đánh đổi quên–học.
- **Scale và geometry đóng góp gần ngang nhau, cộng lại mới đủ.** Chỉ
  geometry (sum+grafted, norm bước bị ép về norm Adam) thu hồi khoảng
  một nửa khoảng cách tới ungrafted; chỉ scale (hướng thô, norm suy giảm
  như bước ungrafted) cũng khoảng một nửa. Grafting ở lr cố định phá gần
  hết lợi ích (forgetting 2,874 so 1,034 ở cấu hình mặc định) vì nó khôi
  phục độ lớn bước mà thống kê cộng dồn đã nén xuống — đúng như bài báo
  mô tả, nhưng trên Pareto thì geometry vẫn còn giá trị riêng.
- **Bảo vệ của sum không yếu đi; của EMA thì mất hẳn — đo trực tiếp.**
  Hệ số nén update dọc hướng task 1 (nhỏ = nén mạnh): sau task 1, sum ở
  3,589 và khi train task 2 thêm 80/240/800/1600 bước nó *giảm* xuống
  3,182 rồi bão hoà. EMA β=0,9 đi ngược: 36,9 → 100 (sàn damping ε, tức
  không còn nén gì, thậm chí khuếch đại); β=0,99 chậm hơn nhưng cũng tới
  ~100 ở 1600 bước. Đây là kiểm chứng trực tiếp khẳng định trung tâm của
  bài báo trong mô hình này (có test đơn điệu).
- **Nhưng ở chân trời ngắn, EMA-ungrafted gần ngang sum.** 80 bước/task,
  EMA không graft β=0,8–0,95 cho forgetting 1,09–1,19 so sum 1,034 ở
  plasticity tương đương. Khác biệt sum-vs-EMA chỉ lộ khi task sau đủ dài
  để EMA quên thống kê cũ. β=0,999 lại tệ bất ngờ (forgetting 2,787):
  EMA chuẩn hoá với β→1 giữ thống kê đầu quá lâu, không đơn điệu tiến về
  hành vi của sum.
- **Bảo vệ là hiệu ứng chân trời hữu hạn: train đủ lâu vẫn quên.** Tăng
  bước/task 40 → 640, forgetting của sum tăng 0,679 → 2,649 (AdamW bão
  hoà 3,78), plasticity của sum ở 640 bước vẫn 0,057 so AdamW 0,001.
  Bước ungrafted suy giảm ~1/√t nên nó không bao giờ "đóng băng" tuyệt
  đối, nhưng cũng không học trọn task mới trong ngân sách bước cố định —
  cái giá plasticity là có thật và tăng theo số task (8 task: plasticity
  0,494, dù forgetting thấp nhất 0,826 và loss trung bình cuối vẫn tốt
  nhất 0,939).
- **Quay lại task cũ thì bị chính bảo vệ khoá lại.** Chuỗi A-B-A: loss
  task 1 sau khi học lại / loss ban đầu là 0,392 với ungrafted, so AdamW
  0,096, Muon 0,146, Shampoo EMA+graft 0,000, và sum-reset 0,061. Trạng
  thái tích luỹ không phân biệt "đừng quên" với "đừng học lại": cùng một
  cơ chế nén cả hai.
- **Đóng băng thống kê thì phân kỳ.** sum-frozen (giữ preconditioner sau
  task 1) phát nổ ngay ở task 2: hướng chưa từng thấy gradient bị
  khuếch đại bởi sàn damping (ε^-1/2 = 100× với ε=10^-4) mà không có
  thống kê mới nào nén lại. Bảo vệ an toàn cần thống kê tiếp tục cập
  nhật; "giữ nguyên bộ nhớ" theo nghĩa đen là không dùng được.
- **Shampoo thực dụng (EMA+graft) quên cả khi task không chồng lấn.**
  Overlap 0 (subspace rời nhau): forgetting của shampoo_ema 1,508, Muon
  0,987, AdamW 0,304, ungrafted 0,157. Preconditioner xoay update vào
  subspace cũ và grafting khuếch đại nó lên; dạng ungrafted nén đúng
  thành phần đó. Đây là trường hợp bài báo không nhấn mạnh: heuristic
  thực dụng không chỉ yếu bảo vệ mà còn chủ động gây quên chéo.
- **Ít nhạy với nhiễu và damping.** Nhiễu gradient tới 1,0 làm plasticity
  cả hai phía xấu đi nhưng tỉ lệ lợi thế forgetting của sum giữ nguyên;
  ε từ 10^-8 tới 1 gần như không đổi kết quả (trừ vai trò sàn khuếch đại
  ở trường hợp frozen/EMA-decay ở trên).

Giới hạn: task bậc hai một ma trận, gradient full-batch (nhiễu cộng
thêm là Gaussian đẳng hướng), Muon/Adam là bản rút gọn, grafting khớp
norm bước Adam. Kết quả nói về cơ chế, không phải về LLM thật.

## Chạy

```bash
python3 -m unittest discover -s tests   # 17 test
python3 benchmarks/bench_ungrafted.py   # 10 bảng, ~47 giây
```

## English summary

Toy numpy simulation of Ungrafted Shampoo (arXiv:2612.16785): a 24×24
matrix parameter learns sequential quadratic tasks with controllable
subspace overlap and target conflict, so forgetting and plasticity are
exact. On the forgetting–plasticity Pareto frontier (learning-rate sweep),
sum-statistics ungrafted Shampoo forgets ~22% less than AdamW at matched
plasticity; scale-only and geometry-only (grafted) ablations each recover
about half the gap. Direct measurement confirms the paper's central
claim: the sum preconditioner's suppression along old-task directions
never weakens (3.589 → 3.182 over 1600 further steps), while EMA
statistics decay to the damping floor (→100, no suppression). Caveats
the toy exposes: at short horizons EMA-ungrafted nearly matches the sum;
protection is a finite-horizon effect (640 steps/task still forgets);
returning to an old task is blocked by the same mechanism (A-B-A
relearning 0.392 vs AdamW 0.096); freezing the statistics diverges via
damping-floor amplification on unseen directions; and practical
EMA+grafted Shampoo forgets even across disjoint subspaces (1.508 vs
0.157 ungrafted) because the preconditioner rotates updates into old
subspaces and grafting amplifies them.
