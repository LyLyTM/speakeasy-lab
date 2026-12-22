# speakeasy-lab

Mô phỏng chính xác quy mô nhỏ của cơ chế **Speakeasy** — kiểm toán
(audit) tín hiệu rẻ trong peer prediction — dựa trên abstract của
arXiv:2612.31719 (Yu & Zhang, nộp 18/12/2026): peer prediction cổ điển
mất bảo đảm trung thực khi tác nhân nộp tín hiệu rẻ tương quan (đầu ra
của các LLM khác nhau); Speakeasy cộng thêm chiến lược audit phạt báo
cáo giống mẫu tín hiệu rẻ mà principal tự lấy mẫu, với thuật toán đa
thức tìm audit tối ưu để báo cáo trung thực là cân bằng Bayes–Nash
nghiêm ngặt có phúc lợi cao nhất khi tác nhân chọn giữa trung thực và
sao chép một tín hiệu rẻ, mở rộng sang trộn nhiều tín hiệu rẻ.

Lab này chỉ đọc được abstract (link toàn văn trên trang abs bị lệch
hướng) nên phần dưới là **tái dựng tường minh**, không tuyên bố tái lập
chứng minh hay thí nghiệm ICLR của tác giả:

- Trạng thái nhị phân `θ`, tín hiệu riêng của tác nhân `X` độ chính xác
  `a`, tín hiệu của peer `Y` cùng kênh, tín hiệu rẻ `C` độ chính xác
  `b` (LLM), mẫu audit `C'` của principal (độ chính xác `b'`, có thể
  trùng hiện thực với `C` với xác suất `ρ`).
- Luật peer prediction gốc trả `1` khi báo cáo khớp báo cáo của peer;
  audit trừ `λ·1[báo cáo = C']`, hoặc ma trận phạt tổng quát
  `w[báo cáo][mẫu] ∈ [0,1]`.
- Tác nhân quan sát cả `X` lẫn `C`; lệch hướng được xét ở mức interim
  từng ô thông tin `(x, c)`, không chỉ ex-ante.

Toàn bộ đường kiểm chứng dùng thư viện chuẩn Python và `Fraction`
chính xác tuyệt đối (kể cả LP audit giải bằng liệt kê đỉnh hữu tỉ).

## Phát hiện chính

1. **Luật gốc sụp đúng khi tín hiệu rẻ tốt hơn tín hiệu riêng.** Biên
   ex-ante trung thực − sao chép phân tích hoá chính xác thành
   `(2a−1)(a−b)`: sao chép thắng iff `b > a` (census lưới
   `a,b ∈ {11/20,…,19/20}`: 36/81 cặp sao chép thắng, đúng các cặp
   `b > a`). Ví dụ `a = 4/5, b = 9/10`: biên `−3/50`.
2. **Ngưỡng audit dạng đóng `λ* = (2a−1)/(2b−1)`.** Biên trung
   thực − sao chép là `(a−b)[(2a−1) − λ(2b−1)]`, nên với `b > a` chỉ
   cần `λ > λ* < 1` (ví dụ trên `λ* = 3/4`, thanh toán trung thực tại
   ngưỡng đúng `1/8`). Nhưng audit cũng có mặt trái: nếu `b < a` thì
   `λ > λ* > 1` *phá* tính trung thực vốn đang thắng (a = 9/10,
   b = 4/5: `λ* = 4/3`, biên tại `λ = 2` là `−1/25`); và nếu `a = b`
   biên bằng 0 với mọi `λ` — audit không phân biệt được hai tín hiệu
   cùng độ chính xác.
3. **Giới hạn phạm vi sắc: audit thắng sao chép nhưng thua "lật báo
   cáo".** Biên trung thực − lật-`X` là
   `(2a−1)[(2a−1) − λ(2b−1)]` — triệt tiêu tại *cùng* `λ*` với dấu
   ngược. Ở mức interim, tại `λ = λ*` **mọi ô `(x,c)` đều bàng quan
   đúng 0**; `λ < λ*` phản ứng tối ưu là MAP của `θ` theo `(x,c)`
   (sao chép khi `x ≠ c`), `λ > λ*` phản ứng tối ưu là *anti-MAP*
   (lật cả khi `x = c`, trung thực khi `x ≠ c`) — trung thực không
   bao giờ là phản ứng tối ưu nghiêm ngặt ở mọi ô. LP chính xác xác
   nhận không ma trận phạt nào trong `[0,1]⁴` đạt biên interim dương
   (tối đa đúng 0, mọi prior 1/2, 7/10, 9/10; audit tối ưu tại biên 0
   là phạt-khớp `3/4` với kỳ vọng phạt `111/200`). Tức bảo đảm của
   Speakeasy trong tái dựng này đúng trong lớp chiến lược
   {trung thực, sao chép/trộn tín hiệu rẻ} như abstract nêu, và
   không mở rộng sang lệch hướng tuỳ ý khi mẫu audit độc lập có điều
   kiện theo `θ`.
4. **Mẫu audit trùng hiện thực mở cửa sổ nghiêm ngặt.** Nếu mẫu của
   principal là cùng một hiện thực `C` với xác suất `ρ > 0` (LLM tất
   định, cùng prompt), cửa sổ `λ` làm trung thực thắng nghiêm ngặt
   mọi ô mở ra ngay: `ρ = 1/10` cho `(30/49, 210/289)`, `ρ = 1` cho
   `(3/13, 21/37)` với biên maximin `81/481` tại `λ = 192/481`. Ngưỡng
   ex-ante cũng tụt: `ρ = 1/2` cần `λ > 6/17`, `ρ = 1` cần `λ > 3/13`
   thay vì `3/4`. Tương quan hiện thực, không phải độ chính xác, là
   thứ phá vỡ bất khả thi ở mục 3.
5. **Mẫu audit lệch độ chính xác: ngưỡng chỉ phụ thuộc `b'`.**
   `λ* = (2a−1)/(2b'−1)` bất kể `b` của tác nhân (miễn `b > a`):
   audit bằng LLM yếu hơn (`b' = 3/5`) cần `λ > 3`, `b' = 1/2` vô dụng
   hoàn toàn, `b' < 1/2` thì phạt-khớp thưởng cho sao chép.
6. **Cân bằng trung thực ≠ cân bằng duy nhất.** Trong game hai tác
   nhân {trung thực, sao chép}, `λ = 4/5` tạo cân bằng
   (trung thực, trung thực) nhưng (sao chép, sao chép) vẫn là cân
   bằng; ngưỡng hỗn hợp `q(trung thực) = 4/5` là biên lưu vực chọn
   cân bằng. Trung thực trội nghiêm ngặt cần `λ > 1` — tại đó thanh
   toán trung thực đã âm (`−3/50` tại `λ = 1`), va chạm với ràng buộc
   tham gia. Nếu hai tác nhân sao chép *cùng* hiện thực LLM, cân bằng
   sao chép sống sót tới `λ = 13/4` (tại `λ = 4/5` lưu vực trung thực
   chỉ còn `q > 49/50`).
7. **Nhiều tín hiệu rẻ: một đồng nhất thức duy nhất.** Với `k` tín
   hiệu rẻ và phạt `Σλᵢ·1[báo cáo = Cᵢ']`, mọi ô bàng quan đúng khi
   `Σλᵢ(2bᵢ−1) = 2a−1` — kiểm chứng chính xác cho `k = 1..4` chia
   đều, và cả trường hợp chỉ audit tín hiệu *yếu hơn*
   (`b = (9/10, 17/20)`, chỉ phạt tín hiệu thứ hai với `λ = 6/7`).
   Ngược lại audit mạnh một tín hiệu mà bỏ tín hiệu còn lại vẫn thua
   lệch hướng tối ưu từng ô (biên `−741/25000`) dù thắng từng sao
   chép đơn lẻ.
8. **Tín hiệu trị ba và các chi phí phụ.** Với kênh đối xứng trị ba
   (riêng `3/5`, rẻ `4/5`), biên ex-ante lật dấu theo `λ` như nhị
   phân nhưng biên interim tối thiểu tốt nhất trên lưới `λ` vẫn âm
   (`−1/160` tại `λ = 11/20`). Lấy `m` mẫu audit và phạt theo tỉ lệ
   khớp không đổi kỳ vọng, chỉ tập trung phân phối: xác suất sao chép
   thoát audit hoàn toàn là `(9/50)^m` so `(13/50)^m` của trung thực.
   Chi phí nỗ lực `e` cho báo cáo trung thực đẩy ngưỡng lên tuyến
   tính: `e = 1/50` cần `λ > 1`, `e = 1/10` cần `λ > 2`.

## Chạy

```bash
python3 -m unittest discover -s tests   # 31 test
python3 benchmarks/benchmark.py         # 12 bảng census
```

## English summary

Exact small-system reconstruction of Speakeasy-style auditing in peer
prediction (arXiv:2612.31719, abstract only). With private accuracy
`a`, cheap-signal accuracy `b`, agreement scoring and audit penalty
`λ·1[report = principal's sample]`: the base margin factorises as
`(2a−1)(a−b)`; the audit threshold is `λ* = (2a−1)/(2b−1)`; at `λ*`
every interim information cell is exactly indifferent and above `λ*`
the best deviation is anti-MAP report-flipping, so no penalty matrix
in `[0,1]⁴` (exact LP) makes truth strictly interim-optimal when the
audit sample is conditionally independent — the guarantee holds within
the {truth, copy/mix} strategy class. Same-realisation correlation
`ρ > 0` between the agent's cheap signal and the principal's sample
opens a strict window (ρ = 1: λ ∈ (3/13, 21/37)); a mismatched audit
sample shifts the threshold to `(2a−1)/(2b'−1)`; copy–copy remains an
equilibrium until λ > 1 (λ > 13/4 if both copy the same LLM
realisation); multiple cheap signals obey the single indifference
identity `Σλᵢ(2bᵢ−1) = 2a−1`. All arithmetic is exact `Fraction`.
