# Hệ thống Ôn tập Vật Lí – KHTN (Lớp 6 – Lớp 12) cùng Ram Ram

Ứng dụng web (Streamlit) và notebook xử lý dữ liệu (Google Colab) hỗ trợ ôn tập Vật Lí – KHTN từ lớp 6 đến lớp 12 theo hướng RAG (Retrieval-Augmented Generation) kết hợp giải thích bằng Gemini.

## Tính năng chính
- Nạp và chuẩn hóa dữ liệu câu hỏi từ Google Sheets (**5.202 câu hỏi** sau lọc trùng).
- Xây dựng chỉ mục tìm kiếm TF-IDF (`chunks_all_rag.jsonl`) theo lớp và chủ đề.
- Lọc câu hỏi ngoài phạm vi (OOS) trước khi gọi LLM.
- Giải thích đáp án bằng Gemini (`gemini-3.5-flash-lite` làm model chính, có fallback model dự phòng).
- Đánh giá tự động (truy vấn ngược, câu hỏi diễn giải lại và kiểm thử OOS).

## Cấu trúc thư mục
```text
on-tap-vat-li-khtn/
├── app.py                  # Ứng dụng Streamlit
├── KPDL_app.ipynb          # Notebook pipeline trên Google Colab
├── requirements.txt        # Danh sách thư viện Python
└── README.md               # Hướng dẫn dự án
