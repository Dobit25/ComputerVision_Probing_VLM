# Báo cáo cuối kỳ (IEEE, 5 trang)

[PDF](final_report.pdf), [LaTeX](main.tex). Chặng 4 (WS5) của [1124.md](../../1124.md).

## Định dạng

- Template IEEE conference (IEEEtran, hai cột, Times New Roman 10pt), đúng khung thầy yêu cầu: **Introduction** (vấn đề, tổng quan, đóng góp), **Related Work** (ai làm gì, khoảng trống, bảng đối chiếu), **Methodology** (loại nghiên cứu, RQ1-RQ4, phương pháp), **Results**, **Discussion** (diễn giải, giới hạn, hướng phát triển, kết luận).
- Dài **5 trang** kể cả tài liệu tham khảo, theo khung 4-5 trang thầy đưa (thay cho mốc 6-8 trang ghi trong plan).
- Chỉ dùng dấu gạch nối (không en dash, em dash hay dấu trừ), không nhắc AI, không nhắc kho mã nguồn trực tuyến. Một checkpoint CLIP ViT-B/32, không khái quát cho mọi VLM.
- **9 tài liệu tham khảo chọn lọc**: CLIP, 6 công trình thầy nêu (ARO, Winoground, What'sUp, VSR, NegBench, ReCLIP), Paiss et al. (counting), M-CLIP (đa ngôn ngữ). Mỗi khẳng định về tài liệu khớp với tóm tắt gốc; danh sách đầy đủ 25 mục đã kiểm nằm ở `docs/references/final_literature.bib`.

## Số liệu không gõ tay

Mọi con số trong bài là macro trong `numbers.tex` và `tables.tex`, sinh bởi `vlm_probe/final_report_builder.py` từ artifact đã audit (T1, T2, IAA Set B, Set C, WS3, baseline, prompt, category, tiếng Việt). Tài liệu tham khảo (`references.tex`) sinh từ [final_literature.bib](../../docs/references/final_literature.bib) đã kiểm nguồn, theo thứ tự trích dẫn. Hình lấy từ [final_diagnostics_v1](../final_diagnostics_v1/figures/). `sources.json` ghi SHA-256 của mọi đầu vào và file sinh ra.

## Tái lập

```powershell
python -m vlm_probe.final_report_builder           # sinh numbers.tex, tables.tex, references.tex, figures/, sources.json
python -m vlm_probe.final_report_builder --check   # kiểm đồng bộ với artifact, macro, ký tự gạch, chữ AI
cd reports/final_report_v1
tectonic main.tex                                   # rồi đổi tên main.pdf thành final_report.pdf
```

`--check` báo lỗi nếu số liệu, bảng, tài liệu hay hình lệch với artifact, nếu `main.tex` có số thập phân gõ tay, có macro chưa định nghĩa, có dấu gạch dài, nhắc AI hoặc nhắc GitHub.

## Trước khi nộp

- MSSV của Nguyễn Dương Hiếu là `1123035` (đã được Hiếu xác nhận ngày 29/11/2026, dù ngắn hơn các MSSV khác một chữ số).
- Cả nhóm đọc lại phần số liệu và thông tin tác giả.
