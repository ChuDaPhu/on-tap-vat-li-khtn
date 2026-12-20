import io
import os
import re
import time
import random
import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from googleapiclient.errors import HttpError
from google import genai
from google.genai import types

st.set_page_config(
    page_title="Ôn tập Vật Lí – KHTN (Lớp 6 – Lớp 12) cùng Ram Ram",
    page_icon="📐",
    layout="wide",
)

# ==============================================================================
# 1. CẤU HÌNH & XÁC THỰC GOOGLE DRIVE
# ==============================================================================
OOS_PHRASE = "Không có thông tin này trong tài liệu SGK và sheet hiện có."
QUIZ_TYPES = ("Trắc nghiệm (A/B/C/D)", "Đúng / Sai")
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
SGK_MIN_SCORE = 0.08


def get_secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.environ.get(name, default).strip()


def extract_folder_id(val: str) -> str:
    s = str(val or "").strip()
    m = re.search(r"/folders/([a-zA-Z0-9_-]+)", s)
    return m.group(1) if m else s


@st.cache_resource
def get_drive_service():
    if "gcp_service_account" not in st.secrets:
        return None
    info = dict(st.secrets["gcp_service_account"])
    creds = service_account.Credentials.from_service_account_info(info, scopes=SCOPES)
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def safe_execute(request, max_retries=4):
    for attempt in range(max_retries):
        try:
            return request.execute()
        except HttpError as e:
            status = getattr(e.resp, "status", None)
            if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep((2 ** attempt) + random.uniform(0.2, 0.8))
            else:
                raise


def download_drive_file_bytes(service, file_id: str, mime_type: str = "") -> bytes:
    if mime_type == "application/vnd.google-apps.spreadsheet":
        request = service.files().export_media(
            fileId=file_id,
            mimeType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        request = service.files().get_media(fileId=file_id)
    buf = io.BytesIO()
    downloader = MediaIoBaseDownload(buf, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buf.getvalue()


def scan_drive_tree(service, root_id: str):
    """Quét cây thư mục gốc 1 lần: trả về (images, pdfs, warnings)."""
    images, pdfs, warnings = [], [], []
    if not root_id:
        return images, pdfs, ["Chưa cấu hình ROOT_FOLDER_ID (hoặc IMAGES_FOLDER_ID) trong Secrets."]

    queue = [(root_id, "ROOT")]
    while queue:
        curr_id, curr_path = queue.pop(0)
        page_token = None
        while True:
            try:
                res = safe_execute(
                    service.files().list(
                        q=f"'{curr_id}' in parents and trashed = false",
                        fields="nextPageToken, files(id, name, mimeType)",
                        pageSize=200,
                        pageToken=page_token,
                        supportsAllDrives=True,
                        includeItemsFromAllDrives=True,
                    )
                )
            except Exception as e:
                warnings.append(f"Lỗi quét thư mục {curr_path}: {e}")
                break

            for item in res.get("files", []):
                mtype = item.get("mimeType", "")
                name = item.get("name", "")
                if mtype == "application/vnd.google-apps.folder":
                    queue.append((item["id"], f"{curr_path}/{name}"))
                elif mtype.startswith("image/") or re.search(r"\.(png|jpg|jpeg|webp)$", name, re.I):
                    images.append({"id": item["id"], "name": name, "path": curr_path, "mimeType": mtype})
                elif mtype == "application/pdf" or name.lower().endswith(".pdf"):
                    pdfs.append({"id": item["id"], "name": name, "path": curr_path, "mimeType": mtype})

            page_token = res.get("nextPageToken")
            if not page_token:
                break

    return images, pdfs, warnings


# ==============================================================================
# 2. HELPER CHUẨN HÓA DỮ LIỆU & PHÂN LOẠI ĐỘ KHÓ (BÁM SÁT COLAB)
# ==============================================================================
def normalize_grade(val) -> str:
    s = str(val).strip()
    m = re.search(r"(6|7|8|9|10|11|12)", s)
    return m.group(1) if m else s


def detect_sgk_grade(path_str: str, filename: str) -> str:
    low = f"{path_str} {filename}".lower()
    for g in ("12", "11", "10", "9", "8", "7", "6"):
        if re.search(rf"(?:^|[\s_\-/]|lop|khoi|li_|khtn_){g}(?:$|[\s_\-/.])", low):
            return g
    if "67" in low:
        return "6_7"
    if "89" in low:
        return "8_9"
    return "Chưa rõ"


def detect_subject(text: str, fallback_source: str = "") -> str:
    low = f"{text} {fallback_source}".lower()
    if any(k in low for k in ("khtn", "khoa học tự nhiên", "hóa", "sinh")):
        return "KHTN"
    return "Vật lí"


def detect_sgk_section(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if re.match(r"^(Bài|BÀI|Chủ đề|CHỦ ĐỀ|Phần|PHẦN|Mục|Chương|CHƯƠNG|I\.|II\.|III\.|IV\.|[1-9]\.)\s", s):
            return s[:120]
    return "Nội dung chung trên trang"


def format_source_label(q: dict, best_sgk: dict = None) -> str:
    grade = (best_sgk or {}).get("grade")
    if not grade or grade in ("Chưa rõ", "6_7", "8_9"):
        grade = q.get("grade") or "Chưa rõ"
    if best_sgk and best_sgk.get("page"):
        subject = detect_subject(f"{best_sgk.get('book', '')} {best_sgk.get('section', '')}", q.get("source", ""))
        return f"Khối {grade} | Môn: {subject} | {best_sgk['book']} | Trang PDF: {best_sgk['page']}"
    excel_page = q.get("page") or "Chưa rõ"
    excel_subj = detect_subject(q.get("topic", ""), q.get("source", ""))
    return f"Khối {grade} | Môn: {excel_subj} | Trang: {excel_page} (Sheet)"


def has_valid_page_citation(text: str) -> bool:
    m = re.search(r"📖[^\n]*Nguồn[^\n]*", text, re.I)
    if not m:
        return False
    line = m.group(0)
    if re.search(r"\bSheet\s*#?\d*\b", line, re.I) and not re.search(r"Trang", line, re.I):
        return False
    return bool(re.search(r"(Trang(\s*PDF)?\s*[:#]?\s*\d+|tr\.\s*\d+)", line, re.I))


def find_sgk_page_strict(q: dict, sgk_pages: list):
    """Dò trang SGK theo khối và số trang, ưu tiên đúng môn và tên bộ sách ghi trong Sheet."""
    m_page = re.search(r"\d+", str(q.get("page", "")))
    if not m_page:
        return None
    page_num = int(m_page.group(0))
    g_target = normalize_grade(q.get("grade", ""))
    q_subj = detect_subject(q.get("topic", ""), q.get("source", "")).lower()
    q_src = str(q.get("source", "")).lower()

    series_hints = []
    if any(k in q_src for k in ("cánh diều", "canh dieu", "cd")):
        series_hints = ["canh", "dieu", "cánh diều", "cd"]
    elif any(k in q_src for k in ("kết nối", "kntt", "ket noi")):
        series_hints = ["ket", "noi", "kntt", "kết nối"]
    elif any(k in q_src for k in ("chân trời", "ctst", "chan troi")):
        series_hints = ["chan", "troi", "ctst", "chân trời"]

    best_match = None
    best_rank = -1
    for p in sgk_pages:
        if p["page"] != page_num:
            continue
        pg = str(p.get("grade", ""))
        if g_target and not (pg == g_target or g_target in pg):
            continue
        p_book = f"{p.get('book', '')} {p.get('path', '')}".lower()
        p_subj = detect_subject(f"{p.get('book', '')} {p.get('section', '')}").lower()

        rank = 1
        if p_subj == q_subj:
            rank += 2
        if series_hints and any(h in p_book for h in series_hints):
            rank += 3

        if rank > best_rank:
            best_rank = rank
            best_match = p

    return best_match


def resolve_sgk_page_from_reply(reply: str, q: dict, sgk_pages: list):
    """Chỉ nhận trang SGK khớp Khối + Bộ sách + Môn với số Trang PDF Gemini trích dẫn."""
    m_reply = re.search(r"Trang\s*PDF\s*[:#]?\s*(\d+)", reply, re.I)
    if not m_reply:
        return None
    page_num = int(m_reply.group(1))
    g_target = normalize_grade(q.get("grade", ""))
    q_subj = detect_subject(q.get("topic", ""), q.get("source", "")).lower()

    m_book = re.search(r"(Cánh diều|Kết nối|Chân trời|KNTT|CTST)", reply, re.I)
    book_hint = m_book.group(1).lower().strip() if m_book else ""

    candidates = [p for p in sgk_pages if p["page"] == page_num]
    if not candidates:
        return None

    scored = []
    for p in candidates:
        pg = str(p.get("grade", ""))
        p_book = f"{p.get('book', '')} {p.get('path', '')}".lower()
        p_subj = detect_subject(f"{p.get('book', '')} {p.get('section', '')}").lower()

        grade_ok = bool(g_target and (pg == g_target or g_target in pg))
        book_ok = bool(book_hint and book_hint in p_book)
        if not grade_ok and not book_ok:
            continue

        score = 0
        if grade_ok:
            score += 4
        if p_subj == q_subj:
            score += 3
        if book_ok:
            score += 5
        scored.append((score, p))

    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def get_col_safe(row, candidates):
    for c in candidates:
        if c in row and str(row[c]).strip().lower() not in ("", "nan", "none"):
            return str(row[c]).strip()
    return ""


def parse_options(opt_text: str):
    if not opt_text or str(opt_text).strip().lower() == "nan":
        return []
    text = str(opt_text).strip()
    parts = re.split(r"(?:\r?\n|;)\s*(?=[A-Fa-f][\.\)])", text)
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"\r?\n|;", text) if p.strip()]
    cleaned = []
    letters = ["A", "B", "C", "D", "E", "F"]
    for idx, p in enumerate(parts):
        p = p.strip()
        if not p:
            continue
        body = re.sub(r"^[A-Fa-f][\.\)]\s*", "", p).strip()
        prefix = letters[idx] if idx < len(letters) else letters[-1]
        cleaned.append(f"{prefix}. {body}")
    return cleaned


def parse_answer_letter(ans_text: str, options: list) -> str:
    s = str(ans_text).strip()
    m = re.match(r"^([A-Fa-f])[\.\)\:\s]", s)
    if m:
        return m.group(1).upper()
    if len(s) == 1 and s.upper() in "ABCDEF":
        return s.upper()
    s_low = re.sub(r"^[A-Fa-f][\.\)]\s*", "", s).lower().strip()
    for opt in options:
        body = re.sub(r"^[A-Fa-f][\.\)]\s*", "", opt).lower().strip()
        if s_low and (s_low == body or s_low in body):
            return opt[0].upper()
    return s[:1].upper() if s else ""


def detect_question_type(options: list, ans_raw: str, q_text: str, open_q: str) -> str:
    if len(options) >= 2:
        return "Trắc nghiệm (A/B/C/D)"
    ans_low = (ans_raw or "").strip().lower()
    if ans_low in ("đúng", "dung", "sai", "true", "false", "đ", "d", "s"):
        return "Đúng / Sai"
    if "đúng hay sai" in (q_text or "").lower() or "đúng/sai" in (q_text or "").lower():
        return "Đúng / Sai"
    return "Trả lời ngắn / Tự luận"


def classify_difficulty(row_dict: dict) -> str:
    q_low = str(row_dict.get("question", "")).lower().strip()
    exp_low = str(row_dict.get("explanation", "")).lower().strip()
    hint_low = str(row_dict.get("knowledge_hint", "")).lower().strip()
    need_k = str(row_dict.get("need_knowledge", "")).strip().lower()
    has_extra = need_k in ("có", "co", "yes", "true", "1")
    full_text = f"{q_low} {exp_low} {hint_low}"
    score = 0

    ask_calc = bool(re.search(
        r"\b(tính|xác định|tìm|bao nhiêu|giá trị của|độ lớn của|cường độ|hiệu điện thế|công suất|nhiệt lượng|từ thông|suất điện động|nội năng|độ hụt khối|năng lượng liên kết|chu kì|tần số|bước sóng)\b",
        q_low,
    ))
    has_units_or_formula = bool(re.search(
        r"(\b\d+(?:[.,]\d+)?\s*(?:kg|g|mg|µg|m|cm|mm|km|s|phút|giờ|năm|pa|atm|mmhg|bar|°c|\bk\b|j|kj|mj|ev|mev|w|kw|mw|a|ma|v|kv|t|mt|wb|ω|hz|m/s|m/s²|n)\b|[=×*÷/]|công thức|áp dụng)",
        f"{q_low} {exp_low}",
    ))
    if ask_calc and has_units_or_formula:
        score += 2
    elif ask_calc:
        score += 1

    if re.search(r"\b(vì sao|tại sao|giải thích|chứng minh|so sánh|nhận định nào|phát biểu nào|đồ thị|bảng\s*\d|biến thiên|tỉ lệ thuận|tỉ lệ nghịch)\b", full_text):
        score += 1
    if has_extra:
        score += 1

    return "Dễ" if score <= 1 else ("Vừa" if score == 2 else "Khó")


def is_out_of_scope_question(text: str) -> bool:
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not s:
        return True

    personal_patterns = [
        r"^(tôi|mình|em|anh|chị|tao|tớ)\s+là\s+(ai|gì)\b",
        r"\b(bạn|ram ram|ai|bot)\s+(là ai|tên gì|bao nhiêu tuổi)\b",
        r"\b(mấy giờ|hôm nay ngày|thời tiết|kể chuyện|tán gẫu|yêu tôi)\b",
    ]
    if any(re.search(p, s) for p in personal_patterns):
        return True

    academic_hints = (
        "vật lí", "vật lý", "khtn", "lực", "điện", "từ", "nhiệt", "quang",
        "cơ", "sóng", "hạt nhân", "nguyên tử", "công thức", "đơn vị", "đo",
        "phương án", "đáp án", "câu hỏi", "hình", "sơ đồ", "đồ thị", "bài",
        "sgk", "giải thích", "tính", "đúng", "sai", "khối lượng", "khối",
        "chiều dài", "thể tích", "thời gian", "nhiệt độ", "thước", "cân",
    )
    if len(s.split()) <= 6 and not any(k in s for k in academic_hints):
        return True
    return False


def is_refusal_reply(text: str) -> bool:
    low = (text or "").lower()
    return any(
        k in low
        for k in (
            OOS_PHRASE.lower(),
            "ngoài phạm vi",
            "không có trong tài liệu",
            "không có thông tin này",
            "không liên quan đến tài liệu",
        )
    )


# ==============================================================================
# 3. NẠP GOOGLE SHEET + CHỈ MỤC ẢNH + CHỈ MỤC SGK
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner="Đang tải dữ liệu từ Google Drive...")
def load_drive_bundle(sheet_id: str, root_folder_id: str):
    service = get_drive_service()
    if service is None:
        return [], [], [], ["Chưa cấu hình [gcp_service_account] trong Secrets."]

    warnings = []
    questions = []

    if sheet_id:
        try:
            meta = safe_execute(
                service.files().get(fileId=sheet_id, fields="mimeType", supportsAllDrives=True)
            )
            xlsx_bytes = download_drive_file_bytes(service, sheet_id, meta.get("mimeType", ""))
            xl = pd.ExcelFile(io.BytesIO(xlsx_bytes))
            valid_grades = {"6", "7", "8", "9", "10", "11", "12"}

            for sheet_name in xl.sheet_names:
                df = xl.parse(sheet_name)
                df.columns = [str(c).strip() for c in df.columns]
                if "Câu hỏi" not in df.columns:
                    continue
                for _, row in df.iterrows():
                    q_text = get_col_safe(row, ["Câu hỏi"])
                    if not q_text:
                        continue
                    grade = normalize_grade(get_col_safe(row, ["Lớp"]) or sheet_name)
                    if grade not in valid_grades:
                        continue
                    ans_raw = get_col_safe(row, ["Đáp án đúng"])
                    options = parse_options(get_col_safe(row, ["Các phương án"]))
                    stt_num = re.sub(r"\.0$", "", get_col_safe(row, ["STT"]))
                    open_q = get_col_safe(row, ["Câu hỏi mở"])
                    short_ans = get_col_safe(row, ["Câu trả lời ngắn", "Câu trả lời chuẩn"])
                    exp_tmp = get_col_safe(row, ["Giải thích ngắn"])
                    if not short_ans and ans_raw:
                        clean_ans = re.sub(r"^[A-Fa-f][\.\)]\s*", "", ans_raw).strip()
                        short_ans = f"{clean_ans}. {exp_tmp}".strip(" .")

                    item = {
                        "uid": f"L{grade}_{stt_num}_{len(questions)+1}",
                        "stt": stt_num,
                        "grade": grade,
                        "topic": get_col_safe(row, ["Chủ đề"]) or "Chưa phân loại",
                        "source": get_col_safe(row, ["Tên nguồn"]),
                        "page": get_col_safe(row, ["Trang hoặc URL nguồn"]),
                        "img_ref": get_col_safe(row, ["Thư mục ảnh trên Drive", "Ảnh chính trên Drive", "Link ảnh"]),
                        "question": q_text,
                        "open_question": open_q,
                        "options": options,
                        "answer_letter": parse_answer_letter(ans_raw, options),
                        "answer_full": ans_raw,
                        "short_answer": short_ans,
                        "explanation": exp_tmp,
                        "crop_info": get_col_safe(row, ["Vùng hoặc đối tượng liên quan"]),
                        "image_caption": get_col_safe(row, ["Mô tả hình ảnh", "Mô tả ảnh", "Ngữ cảnh ảnh"]),
                        "need_knowledge": get_col_safe(row, ["Cần tri thức bổ sung?"]),
                        "knowledge_hint": get_col_safe(row, ["Tri thức gợi ý"]),
                        "question_type": detect_question_type(options, ans_raw, q_text, open_q),
                    }
                    item["difficulty"] = classify_difficulty(item)
                    questions.append(item)
        except Exception as e:
            warnings.append(f"Lỗi đọc Google Sheet ({sheet_id}): {e}")

    images_meta, pdf_files, scan_warns = scan_drive_tree(service, root_folder_id)
    warnings.extend(scan_warns)

    sgk_pages = []
    for pf in pdf_files:
        try:
            pdf_bytes = download_drive_file_bytes(service, pf["id"], pf["mimeType"])
            grade = detect_sgk_grade(pf["path"], pf["name"])
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            last_section = "Nội dung chung"
            for idx in range(len(doc)):
                text = doc[idx].get_text("text").strip()
                sec = detect_sgk_section(text) if text else "Trang scan (không có lớp văn bản)"
                if sec not in ("Nội dung chung trên trang", "Trang scan (không có lớp văn bản)"):
                    last_section = sec
                sgk_pages.append({
                    "id": pf["id"],
                    "book": pf["name"],
                    "path": pf["path"],
                    "grade": grade,
                    "page": idx + 1,
                    "section": last_section,
                    "text": text,
                })
            doc.close()
        except Exception as e:
            warnings.append(f"Bỏ qua PDF {pf['name']}: {e}")

    return questions, images_meta, sgk_pages, warnings


@st.cache_data(ttl=3600)
def fetch_drive_bytes(file_id: str) -> bytes:
    service = get_drive_service()
    if not service or not file_id:
        return b""
    return download_drive_file_bytes(service, file_id)


@st.cache_data(ttl=3600)
def render_sgk_page_png(file_id: str, page_num: int, dpi: int = 120) -> bytes:
    pdf_bytes = fetch_drive_bytes(file_id)
    if not pdf_bytes:
        return b""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if page_num < 1 or page_num > len(doc):
        doc.close()
        return b""
    pix = doc[page_num - 1].get_pixmap(dpi=dpi)
    out = pix.tobytes("png")
    doc.close()
    return out


# ==============================================================================
# 4. KHỚP ẢNH CÂU HỎI (BÁM SÁT COLAB)
# ==============================================================================
def extract_stt_prefixes(q: dict):
    prefixes = set()
    grade = q["grade"]
    stt = q["stt"]
    img_ref = q.get("img_ref", "")

    m_ref = re.search(r"(STT_?\d+)", img_ref, re.I)
    if m_ref:
        prefixes.add(m_ref.group(1).upper())

    for m_crop in re.finditer(r"(STT_?\d+)_crop", q.get("crop_info", ""), re.I):
        prefixes.add(m_crop.group(1).upper())

    if stt.isdigit():
        num = int(stt)
        prefixes.update([f"STT{num:03d}", f"STT_{num:03d}", f"STT{grade}{num:03d}", f"STT_{grade}{num:03d}"])

    return list(prefixes)


def find_main_image_meta(q: dict, images_meta: list):
    grade = q["grade"]
    prefixes = extract_stt_prefixes(q)
    img_ref = q.get("img_ref", "")

    m_id = re.search(r"(?:/d/|id=)([a-zA-Z0-9_-]{20,})", img_ref)
    if m_id:
        return {"id": m_id.group(1), "name": f"{q['uid']}_main.png"}

    hints = {
        "6": ["67", "_6"], "7": ["67", "_7"],
        "8": ["_8", "89"], "9": ["_9", "89"],
        "10": ["_10"], "11": ["_11"], "12": ["_12"],
    }.get(grade, [f"_{grade}"])

    matched_main = None
    candidates = []
    for f in images_meta:
        fname_up = f["name"].upper()
        fpath_up = f["path"].upper()
        in_grade = any(h.upper() in fpath_up for h in hints)

        if img_ref and not img_ref.startswith("http") and img_ref.lower() in f["name"].lower():
            if in_grade or matched_main is None:
                matched_main = f

        for px in prefixes:
            if fname_up.startswith(px + "_") or fname_up.startswith(px + "."):
                candidates.append((in_grade, f))
                break

    candidates.sort(key=lambda x: (not x[0], x[1]["name"]))
    for _, f in candidates:
        low = f["name"].lower()
        if "copy" in low or "crop" in low:
            continue
        if matched_main is None:
            matched_main = f

    return matched_main


# ==============================================================================
# 5. TRUY HỒI TRI THỨC (SHEET + PDF SGK) & GEMINI FALLBACK
# ==============================================================================
class PhysicsRAGRetriever:
    def __init__(self, items: list):
        self.items = items
        self.corpus = [
            " | ".join(filter(None, [
                f"Lớp {q['grade']}", q["topic"], q["question"], q["open_question"],
                " ".join(q["options"]), q["answer_full"], q["image_caption"],
                q["crop_info"], q["knowledge_hint"], q["explanation"], q["short_answer"],
            ])).lower()
            for q in items
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1) if self.corpus else None
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus) if self.corpus else None

    def search(self, query_text: str, grade_filter: str = "Tất cả", top_k: int = 3, pinned_uid: str = None):
        if not self.items or self.tfidf_matrix is None:
            return []
        q_clean = (query_text or "").strip().lower()
        scores = np.zeros(len(self.items))
        if q_clean:
            scores = cosine_similarity(self.vectorizer.transform([q_clean]), self.tfidf_matrix).flatten()

        results = []
        if pinned_uid:
            for idx, item in enumerate(self.items):
                if item["uid"] == pinned_uid:
                    results.append((item, max(float(scores[idx]), 0.99)))
                    break

        g_target = normalize_grade(grade_filter) if grade_filter != "Tất cả" else None
        for idx in np.argsort(scores)[::-1]:
            item = self.items[idx]
            if pinned_uid and item["uid"] == pinned_uid:
                continue
            if g_target and item["grade"] != g_target:
                continue
            if scores[idx] <= 0.01 and len(results) >= 1:
                continue
            results.append((item, float(scores[idx])))
            if len(results) >= top_k:
                break
        return results[:top_k]


class SGKPageRetriever:
    def __init__(self, pages: list):
        self.pages = [p for p in pages if len((p.get("text") or "").strip()) >= 40]
        self.corpus = [
            f"Lớp {p['grade']} | {p['book']} | {p['section']} | {p['text']}".lower()
            for p in self.pages
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1) if self.corpus else None
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus) if self.corpus else None

    def search(self, query_text: str, grade_filter: str = "Tất cả", top_k: int = 2):
        if not self.pages or self.tfidf_matrix is None:
            return []
        q_clean = (query_text or "").strip().lower()
        if not q_clean:
            return []
        scores = cosine_similarity(self.vectorizer.transform([q_clean]), self.tfidf_matrix).flatten()
        g_target = normalize_grade(grade_filter) if grade_filter != "Tất cả" else None

        exact_hits, fallback_hits = [], []
        for idx in np.argsort(scores)[::-1]:
            p = self.pages[idx]
            sc = float(scores[idx])
            if sc <= 0.01:
                continue
            pg = str(p["grade"])
            if not g_target or pg == g_target or (g_target in pg):
                exact_hits.append((p, sc))
            elif pg == "Chưa rõ":
                fallback_hits.append((p, sc))

        return exact_hits[:top_k] if exact_hits else fallback_hits[:top_k]


def call_gemini_with_fallback(client, contents, system_instruction):
    last_err = None
    for model_name in ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.0-flash"]:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.15,
                ),
            )
            text = (resp.text or "").strip()
            if text:
                return text, model_name
        except Exception as e:
            last_err = e
            if "404" in str(e) or "NOT_FOUND" in str(e):
                continue
            raise
    raise last_err


# ==============================================================================
# 6. GIAO DIỆN CHÍNH STREAMLIT
# ==============================================================================
st.title("📐 Hệ thống Ôn tập Vật Lí – KHTN Trực quan (Lớp 6 – Lớp 12) cùng Ram Ram")

sheet_id = get_secret("SHEET_ID")
root_folder_id = extract_folder_id(
    get_secret("ROOT_FOLDER_ID") or get_secret("IMAGES_FOLDER_ID") or get_secret("SGK_FOLDER_ID")
)

QUESTIONS, ALL_IMAGES, SGK_PAGES, DRIVE_WARNINGS = load_drive_bundle(sheet_id, root_folder_id)

top_l, top_r = st.columns([4, 1])
with top_l:
    st.caption(f"Đã tải: {len(QUESTIONS)} câu hỏi • {len(ALL_IMAGES)} ảnh • {len(SGK_PAGES)} trang SGK")
with top_r:
    if st.button("🔄 Làm mới dữ liệu"):
        st.cache_data.clear()
        st.rerun()

if DRIVE_WARNINGS:
    with st.expander(f"⚠️ Cảnh báo tải Drive ({len(DRIVE_WARNINGS)})", expanded=False):
        for w in DRIVE_WARNINGS:
            st.warning(w)

if not QUESTIONS:
    st.warning("Chưa đọc được câu hỏi từ Drive. Kiểm tra `SHEET_ID`, `ROOT_FOLDER_ID`, `gcp_service_account` và quyền Viewer.")
    st.stop()

RAG_RETRIEVER = PhysicsRAGRetriever(QUESTIONS)
SGK_RETRIEVER = SGKPageRetriever(SGK_PAGES)

quiz_pool = [q for q in QUESTIONS if q["question_type"] in QUIZ_TYPES]
c1, c2, c3, c4 = st.columns(4)
grade_f = c1.selectbox("Chọn Khối lớp", ["Tất cả"] + [f"Lớp {g}" for g in ["6", "7", "8", "9", "10", "11", "12"]])
g_num = normalize_grade(grade_f) if grade_f != "Tất cả" else None
topics = ["Tất cả"] + sorted({q["topic"] for q in quiz_pool if (not g_num or q["grade"] == g_num)})
topic_f = c2.selectbox("Chủ đề / Bài học", topics)
qtype_f = c3.selectbox("Dạng câu hỏi", ["Tất cả", "Trắc nghiệm (A/B/C/D)", "Đúng / Sai"])
diff_f = c4.selectbox("Mức độ khó", ["Tất cả", "Dễ", "Vừa", "Khó"])

filtered = [
    q for q in quiz_pool
    if (not g_num or q["grade"] == g_num)
    and (topic_f == "Tất cả" or q["topic"] == topic_f)
    and (qtype_f == "Tất cả" or q["question_type"] == qtype_f)
    and (diff_f == "Tất cả" or q["difficulty"] == diff_f)
]

st.session_state.setdefault("q_idx", 0)
st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("last_sgk_png", b"")
st.session_state.setdefault("last_sgk_caption", "")

o1, o2, o3 = st.columns([1, 1, 2])
random_q = o1.checkbox("🎲 Câu hỏi ngẫu nhiên")
shuffle_opts = o2.checkbox("🔀 Đảo các ý A, B, C, D")
o3.caption(f"Tổng câu phù hợp: {len(filtered)}")

if not filtered:
    st.info("Không có câu hỏi khớp bộ lọc hiện tại.")
    st.stop()

st.session_state.q_idx = max(0, min(st.session_state.q_idx, len(filtered) - 1))
q = filtered[st.session_state.q_idx]

# Reset ảnh trang SGK cũ khi đổi sang câu hỏi khác
if st.session_state.get("last_q_uid") != q["uid"]:
    st.session_state["last_q_uid"] = q["uid"]
    st.session_state["last_sgk_png"] = b""
    st.session_state["last_sgk_caption"] = ""

img_meta = find_main_image_meta(q, ALL_IMAGES)

left, right = st.columns([5, 6])
with left:
    st.subheader("🖼️ Hình ảnh bài học")
    if img_meta:
        img_bytes = fetch_drive_bytes(img_meta["id"])
        if img_bytes:
            st.image(img_bytes, use_container_width=True)
        else:
            st.caption("Không tải được nội dung ảnh từ Drive.")
    else:
        st.caption("Không có ảnh khớp cho câu hỏi này.")

with right:
    st.markdown(
        f"**Câu {st.session_state.q_idx + 1} / {len(filtered)}** • "
        f"Lớp {q['grade']} • Độ khó: {q['difficulty']} • {q['question_type']}"
    )
    st.caption(q["topic"])
    st.write(q["question"])
    if q["knowledge_hint"]:
        st.info(f"💡 Tri thức bổ sung (SGK): {q['knowledge_hint']}")

    if q["question_type"] == "Đúng / Sai":
        choices = ["Đúng", "Sai"]
        ans_low = (q.get("answer_full") or "").strip().lower()
        correct_val = "Đúng" if ans_low in ("đúng", "dung", "true", "đ", "d", "1") else "Sai"
    else:
        letters = ["A", "B", "C", "D", "E", "F"]
        items = []
        for i, opt in enumerate(q["options"]):
            m = re.match(r"^([A-Fa-f])[\.\)]\s*", opt)
            old_l = m.group(1).upper() if m else letters[i]
            body = re.sub(r"^[A-Fa-f][\.\)]\s*", "", opt).strip()
            items.append((body, old_l == q["answer_letter"]))
        cache_key = f"opts_{q['uid']}_{shuffle_opts}"
        if cache_key not in st.session_state:
            if shuffle_opts:
                random.shuffle(items)
            st.session_state[cache_key] = items
        items = st.session_state[cache_key]
        choices = [f"{letters[i]}. {body}" for i, (body, _) in enumerate(items)]
        correct_val = next((choices[i] for i, (_, ok) in enumerate(items) if ok), q["answer_full"])

    user_choice = st.radio("Chọn phương án trả lời:", choices, index=None, key=f"radio_{q['uid']}_{shuffle_opts}")
    if user_choice:
        if user_choice == correct_val:
            st.success(f"✅ Chính xác! {q['explanation'] or q['short_answer']}\n\n*Nguồn: {q['source']} ({q['page']})*")
        else:
            st.error("❌ Chưa chính xác! Hãy quan sát kỹ lại hình ảnh bài học để thử lại nhé.")

    b1, b2, b3 = st.columns(3)
    if b1.button("← Câu trước"):
        if random_q and len(filtered) > 1:
            st.session_state.q_idx = random.choice([i for i in range(len(filtered)) if i != st.session_state.q_idx])
        else:
            st.session_state.q_idx = (st.session_state.q_idx - 1) % len(filtered)
        st.rerun()
    if b2.button("💡 Xem đáp án"):
        st.info(f"📘 Đáp án đúng: {correct_val}\n\nGiải thích: {q['explanation'] or 'Không có'}\n\n*Nguồn: {q['source']} ({q['page']})*")
    if b3.button("Câu tiếp theo →", type="primary"):
        if random_q and len(filtered) > 1:
            st.session_state.q_idx = random.choice([i for i in range(len(filtered)) if i != st.session_state.q_idx])
        else:
            st.session_state.q_idx = (st.session_state.q_idx + 1) % len(filtered)
        st.rerun()

with st.expander("🧚 Trò chuyện cùng Ram Ram (Hỏi AI về ảnh & SGK)", expanded=False):
    for role, msg in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(msg)

    if st.session_state.chat_history:
        with st.expander("📄 Nguồn trích dẫn (Trang SGK)", expanded=False):
            if st.session_state.last_sgk_caption:
                st.caption(st.session_state.last_sgk_caption)
            if st.session_state.last_sgk_png:
                st.image(st.session_state.last_sgk_png, use_container_width=True)
            else:
                st.caption("Chưa tải được ảnh trang SGK cho lượt này (kiểm tra PDF trong Drive hoặc số trang trích dẫn).")

    c_in, c_clr = st.columns([6, 1])
    prompt = st.chat_input("Hỏi gì về ảnh này?")
    if c_clr.button("🗑️ Xóa chat"):
        st.session_state.chat_history = []
        st.session_state.last_sgk_png = b""
        st.session_state.last_sgk_caption = ""
        st.rerun()

    if prompt:
        key = get_secret("GEMINI_API_KEY")
        sgk_png = b""
        sgk_caption = ""
        if is_out_of_scope_question(prompt):
            reply = OOS_PHRASE
        elif not key:
            reply = "⚠️ **Server chưa được cấu hình Gemini API Key.**"
        else:
            opts_text = "\n".join(q.get("options") or []) or "Đúng / Sai"
            search_q = f"{q['question']} {q['open_question']} {q['topic']} {opts_text} {q['image_caption']} {prompt}"
            top_docs = RAG_RETRIEVER.search(search_q, grade_filter=f"Lớp {q['grade']}", top_k=3, pinned_uid=q["uid"])

            # Kiểm tra khớp SGK theo riêng câu hỏi người dùng để tránh kéo ảnh/nguồn khi hỏi ngoài phạm vi
            top_sgk_prompt = SGK_RETRIEVER.search(prompt, grade_filter=f"Lớp {q['grade']}", top_k=2)
            top_sgk = (
                top_sgk_prompt
                if (top_sgk_prompt and top_sgk_prompt[0][1] >= SGK_MIN_SCORE)
                else SGK_RETRIEVER.search(search_q, grade_filter=f"Lớp {q['grade']}", top_k=2)
            )

            best_sgk, best_sgk_score = (top_sgk[0][0], top_sgk[0][1]) if top_sgk else (None, 0.0)
            if best_sgk and best_sgk_score >= SGK_MIN_SCORE:
                sgk_png = render_sgk_page_png(best_sgk["id"], best_sgk["page"])
                sgk_caption = f"{best_sgk['book']} • Trang PDF: {best_sgk['page']} • Độ khớp: {best_sgk_score:.2f}"
            else:
                best_sgk = None

            evidence_blocks = [
                f"**[Sheet #{r} | Mã: `{d['uid']}` | Lớp {d['grade']} | Độ khớp: `{s:.2f}`]**\n"
                f"- Chủ đề: {d['topic']}\n- Câu hỏi gốc: {d['question']}\n"
                f"- Phương án: {' ; '.join(d['options']) if d['options'] else 'Đúng / Sai'}\n"
                f"- Đáp án đúng: {d['answer_full'] or d['short_answer']}\n"
                f"- Tri thức SGK: {d['knowledge_hint'] or 'Không có'}\n"
                f"- Giải thích chuẩn: {d['explanation'] or d['short_answer']}\n"
                f"- Nguồn: {d['source']} ({d['page']})"
                for r, (d, s) in enumerate(top_docs, 1)
            ]
            sgk_blocks = [
                f"**[SGK #{r} | Khối {p['grade']} | Sách: `{p['book']}` | Trang PDF: {p['page']} | Độ khớp: `{s:.2f}`]**\n"
                f"- Mục / Bài: {p['section']}\n- Nội dung:\n{p['text'][:1200]}"
                for r, (p, s) in enumerate(top_sgk, 1)
                if s >= SGK_MIN_SCORE
            ]
            context_str = "\n\n".join(evidence_blocks + sgk_blocks) or "Không có bằng chứng bổ sung."

            try:
                client = genai.Client(api_key=key)
                system_instruction = (
                    "Bạn là Gia sư AI Vật Lí & KHTN (lớp 6-12). "
                    "Hãy giải thích câu trắc nghiệm, từng phương án A/B/C/D hoặc Đúng/Sai dựa trên dữ liệu câu hỏi, "
                    "đáp án, giải thích trong sheet và đoạn SGK đính kèm (nếu có). "
                    "Không bịa đặt số liệu hoặc số trang sách nếu không có trong ngữ cảnh. "
                    f"Nếu câu hỏi hỏi về danh tính người dùng/AI, chuyện cá nhân, hoặc hoàn toàn nằm ngoài Vật lí/KHTN và không liên quan đến đề hiện tại, "
                    f"CHỈ trả lời đúng câu: '{OOS_PHRASE}', tuyệt đối KHÔNG giải đề hiện tại và KHÔNG ghi dòng nguồn. "
                    "Chỉ khi thực sự trả lời dựa trên tài liệu mới ghi cuối câu (ghi rõ số trang, KHÔNG ghi 'Sheet #1'):\n"
                    "📖 Nguồn: Khối <số khối> | Môn: <Vật lí/KHTN> | <Tên sách> | Trang PDF: <số trang>."
                )
                prompt_text = (
                    f"### CÂU HỎI & PHƯƠNG ÁN HIỆN TẠI:\n"
                    f"- Mã: `{q['uid']}` (Lớp {q['grade']} - {q['topic']})\n"
                    f"- Đề: {q['question']}\n"
                    f"- Các phương án:\n{opts_text}\n"
                    f"- Đáp án chuẩn: {q['answer_full'] or q['short_answer']}\n"
                    f"- Gợi ý: {q['knowledge_hint']}\n"
                    f"- Giải thích chuẩn: {q['explanation'] or q['short_answer']}\n\n"
                    f"### BẰNG CHỨNG TỪ SHEET & TRANG PDF SGK:\n{context_str}\n\n"
                    f"### CÂU HỎI CỦA HỌC SINH:\n{prompt}"
                )
                contents = [prompt_text]
                if img_meta:
                    img_b = fetch_drive_bytes(img_meta["id"])
                    if img_b:
                        contents.append(Image.open(io.BytesIO(img_b)))
                if sgk_png:
                    contents.append(Image.open(io.BytesIO(sgk_png)))

                reply, _ = call_gemini_with_fallback(client, contents, system_instruction)
                if is_refusal_reply(reply):
                    reply = OOS_PHRASE
                    sgk_png = b""
                    sgk_caption = ""
                else:
                    resolved_sgk = best_sgk if (best_sgk and sgk_png) else None

                    # Ưu tiên bắt đúng Trang PDF khớp Khối + Bộ sách + Môn mà Gemini trích dẫn
                    if not resolved_sgk:
                        matched_reply_p = resolve_sgk_page_from_reply(reply, q, SGK_PAGES)
                        if matched_reply_p:
                            png_try = render_sgk_page_png(matched_reply_p["id"], matched_reply_p["page"])
                            resolved_sgk = matched_reply_p
                            sgk_png = png_try
                            sgk_caption = (
                                f"{matched_reply_p['book']} • Trang PDF: {matched_reply_p['page']} "
                                + ("(khớp theo trích dẫn)" if png_try else "(không render được PNG từ PDF)")
                            )

                    # Fallback lấy trang SGK theo khối + số trang trong Sheet (ưu tiên môn và bộ sách)
                    if not resolved_sgk:
                        matched_p = find_sgk_page_strict(q, SGK_PAGES)
                        if matched_p:
                            png_try = render_sgk_page_png(matched_p["id"], matched_p["page"])
                            resolved_sgk = matched_p
                            sgk_png = png_try
                            sgk_caption = (
                                f"{matched_p['book']} • Trang PDF: {matched_p['page']} "
                                + ("(khớp theo Sheet)" if png_try else "(không render được PNG từ PDF)")
                            )

                    # Đồng bộ dòng Nguồn theo đúng trang resolved_sgk đã khóa (tránh chữ và ảnh lệch nhau)
                    clean_label = format_source_label(q, resolved_sgk)
                    reply_body = re.sub(r"\n*\s*📖\s*\*?\*?Nguồn\*?\*?:[^\n]*", "", reply).strip()
                    if resolved_sgk or sgk_blocks or has_valid_page_citation(reply):
                        reply = f"{reply_body}\n\n📖 **Nguồn:** {clean_label}"
                    else:
                        reply = reply_body
            except Exception as e:
                reply = f"❌ **Lỗi gọi Gemini API:** {e}"
                sgk_png = b""
                sgk_caption = ""

        st.session_state.last_sgk_png = sgk_png
        st.session_state.last_sgk_caption = sgk_caption
        st.session_state.chat_history.append(("user", prompt))
        st.session_state.chat_history.append(("assistant", reply))
        st.rerun()
