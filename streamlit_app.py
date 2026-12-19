import io
import os
import re
import random
import fitz
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google import genai
from google.genai import types

st.set_page_config(
    page_title="Ôn tập Vật Lí – KHTN (Lớp 6 – Lớp 12)",
    page_icon="📐",
    layout="wide",
)

OOS_PHRASE = "Không có thông tin này trong tài liệu SGK và sheet hiện có."
QUIZ_TYPES = ("Trắc nghiệm (A/B/C/D)", "Đúng / Sai")
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


def get_secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.environ.get(name, default).strip()


@st.cache_resource
def get_drive_service():
    if "gcp_service_account" not in st.secrets:
        return None
    info = dict(st.secrets["gcp_service_account"])
    creds = service_account.Credentials.from_service_account_info(info, scopes=SCOPES)
    return build("drive", "v3", credentials=creds, cache_discovery=False)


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


def list_drive_files_recursive(service, folder_id: str, prefix: str = ""):
    if not folder_id:
        return []
    out = []
    page_token = None
    while True:
        resp = service.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            fields="nextPageToken, files(id, name, mimeType)",
            pageSize=500,
            pageToken=page_token,
        ).execute()
        for f in resp.get("files", []):
            rel = f"{prefix}/{f['name']}" if prefix else f["name"]
            if f["mimeType"] == "application/vnd.google-apps.folder":
                out.extend(list_drive_files_recursive(service, f["id"], rel))
            else:
                out.append({"id": f["id"], "name": f["name"], "path": rel, "mimeType": f["mimeType"]})
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return out


def normalize_grade(val) -> str:
    m = re.search(r"(6|7|8|9|10|11|12)", str(val).strip())
    return m.group(1) if m else str(val).strip()


def normalize_tf(val: str) -> str:
    s = str(val).strip().lower()
    if s in ("đúng", "dung", "true", "đ", "d", "1"):
        return "Đúng"
    if s in ("sai", "false", "s", "0"):
        return "Sai"
    return str(val).strip()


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
        cleaned.append(f"{letters[min(idx, 5)]}. {body}")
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
    if ans_raw.strip().lower() in ("đúng", "dung", "sai", "true", "false", "đ", "d", "s"):
        return "Đúng / Sai"
    if "đúng hay sai" in q_text.lower() or "đúng/sai" in q_text.lower():
        return "Đúng / Sai"
    return "Trả lời ngắn / Tự luận" if open_q else "Trả lời ngắn / Tự luận"


def classify_difficulty(item: dict) -> str:
    q_low = item["question"].lower()
    exp_low = item["explanation"].lower()
    hint_low = item["knowledge_hint"].lower()
    score = 0
    if re.search(r"\b(tính|xác định|tìm|bao nhiêu|công suất|nhiệt lượng|chu kì|tần số|bước sóng)\b", q_low):
        score += 1
    if re.search(r"(\b\d+(?:[.,]\d+)?\s*(?:kg|m|cm|s|j|w|a|v|hz|n)\b|[=×*÷/])", f"{q_low} {exp_low}"):
        score += 1
    if re.search(r"\b(vì sao|tại sao|giải thích|so sánh|đồ thị)\b", f"{q_low} {exp_low} {hint_low}"):
        score += 1
    if item["need_knowledge"].lower() in ("có", "co", "yes", "true", "1"):
        score += 1
    return "Dễ" if score <= 1 else ("Vừa" if score == 2 else "Khó")


@st.cache_data(ttl=3600, show_spinner="Đang tải dữ liệu từ Google Drive...")
def load_drive_bundle(sheet_id: str, images_folder_id: str, sgk_folder_id: str):
    service = get_drive_service()
    if service is None:
        return [], [], []

    questions = []
    if sheet_id:
        meta = service.files().get(fileId=sheet_id, fields="mimeType").execute()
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
                exp_tmp = get_col_safe(row, ["Giải thích ngắn"])
                short_ans = get_col_safe(row, ["Câu trả lời ngắn", "Câu trả lời chuẩn"]) or ans_raw
                item = {
                    "uid": f"L{grade}_{stt_num}_{len(questions)+1}",
                    "stt": stt_num,
                    "grade": grade,
                    "topic": get_col_safe(row, ["Chủ đề"]) or "Chưa phân loại",
                    "question": q_text,
                    "options": options,
                    "answer_letter": parse_answer_letter(ans_raw, options),
                    "answer_full": ans_raw,
                    "short_answer": short_ans,
                    "explanation": exp_tmp,
                    "need_knowledge": get_col_safe(row, ["Cần tri thức bổ sung?"]),
                    "knowledge_hint": get_col_safe(row, ["Tri thức gợi ý"]),
                    "question_type": detect_question_type(options, ans_raw, q_text, open_q),
                }
                item["difficulty"] = classify_difficulty(item)
                questions.append(item)

    images_meta = [
        f for f in list_drive_files_recursive(service, images_folder_id)
        if re.search(r"\.(png|jpg|jpeg|webp)$", f["name"], re.I)
    ]

    sgk_pages = []
    pdf_files = [f for f in list_drive_files_recursive(service, sgk_folder_id) if f["name"].lower().endswith(".pdf")]
    for pf in pdf_files:
        try:
            pdf_bytes = download_drive_file_bytes(service, pf["id"], pf["mimeType"])
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            m = re.search(r"(?:^|[\s_\-/])(12|11|10|9|8|7|6)(?:[\s_\-.]|$)", pf["path"].lower())
            grade = m.group(1) if m else "Chưa rõ"
            for idx in range(len(doc)):
                txt = doc[idx].get_text("text").strip()
                if len(txt) >= 40:
                    sgk_pages.append({"book": pf["name"], "file_id": pf["id"], "grade": grade, "page": idx + 1, "text": txt})
            doc.close()
        except Exception:
            pass

    return questions, images_meta, sgk_pages


@st.cache_data(ttl=3600)
def fetch_image_bytes(file_id: str) -> bytes:
    service = get_drive_service()
    if not service or not file_id:
        return b""
    return download_drive_file_bytes(service, file_id)


def find_main_image_meta(q: dict, images_meta: list):
    grade = q["grade"]
    stt = q["stt"].strip()
    hints = {
        "6": ["67", "_6", "khoi_6"],
        "7": ["67", "_7", "khoi_7"],
        "8": ["_8", "89", "khoi_8"],
        "9": ["_9", "89", "khoi_9"],
        "10": ["_10", "khoi_10"],
        "11": ["_11", "khoi_11"],
        "12": ["_12", "khoi_12"],
    }.get(grade, [f"_{grade}"])

    tokens = set()
    if stt:
        tokens.add(f"L{grade}_{stt}")
        tokens.add(f"STT{stt}")
        tokens.add(f"STT_{stt}")
        if stt.isdigit():
            n = int(stt)
            tokens.update([
                f"STT{n:03d}",
                f"STT_{n:03d}",
                f"STT{grade}{n:03d}",
                f"L{grade}_{n:03d}",
            ])

    candidates = []
    for f in images_meta:
        name_u = f["name"].upper()
        path_u = f["path"].upper()
        is_aux = ("COPY" in name_u) or ("CROP" in name_u)
        in_grade = any(h.upper() in path_u for h in hints)
        matched = any(
            name_u.startswith(t + "_")
            or name_u.startswith(t + ".")
            or f"_{t}_" in name_u
            or f"_{t}." in name_u
            for t in (x.upper() for x in tokens)
        )
        if matched:
            candidates.append((is_aux, not in_grade, f["name"], f))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    return candidates[0][3]


st.title("📐 Hệ thống Ôn tập Vật Lí – KHTN (Lớp 6 – Lớp 12)")

top_l, top_r = st.columns([4, 1])
with top_r:
    if st.button("🔄 Làm mới dữ liệu"):
        st.cache_data.clear()
        st.rerun()

sheet_id = get_secret("SHEET_ID")
images_folder_id = get_secret("IMAGES_FOLDER_ID")
sgk_folder_id = get_secret("SGK_FOLDER_ID")

QUESTIONS, ALL_IMAGES, SGK_PAGES = load_drive_bundle(sheet_id, images_folder_id, sgk_folder_id)

with top_l:
    st.caption(f"Đã tải: {len(QUESTIONS)} câu hỏi • {len(ALL_IMAGES)} ảnh • {len(SGK_PAGES)} trang SGK")

if not QUESTIONS:
    st.warning("Chưa đọc được câu hỏi từ Drive. Kiểm tra `SHEET_ID`, `gcp_service_account` trong Secrets và quyền Viewer của email `streamlit-reader@vatli-518213.iam.gserviceaccount.com`.")
    st.stop()

if SGK_PAGES:
    S_CORPUS = [f"Lớp {p['grade']} | {p['book']} | {p['text']}".lower() for p in SGK_PAGES]
    S_VEC = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    S_MAT = S_VEC.fit_transform(S_CORPUS)
else:
    S_VEC = S_MAT = None

quiz_pool = [q for q in QUESTIONS if q["question_type"] in QUIZ_TYPES]
c1, c2, c3, c4 = st.columns(4)
grade_f = c1.selectbox("Khối lớp", ["Tất cả"] + [f"Lớp {g}" for g in ["6", "7", "8", "9", "10", "11", "12"]])
g_num = normalize_grade(grade_f) if grade_f != "Tất cả" else None
topics = ["Tất cả"] + sorted({q["topic"] for q in quiz_pool if (not g_num or q["grade"] == g_num)})
topic_f = c2.selectbox("Chủ đề", topics)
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

o1, o2, o3 = st.columns([1, 1, 2])
random_q = o1.checkbox("🎲 Câu hỏi ngẫu nhiên")
shuffle_opts = o2.checkbox("🔀 Đảo A/B/C/D")
o3.caption(f"Tổng câu phù hợp: {len(filtered)}")

if not filtered:
    st.info("Không có câu hỏi khớp bộ lọc hiện tại.")
    st.stop()

st.session_state.q_idx = max(0, min(st.session_state.q_idx, len(filtered) - 1))
q = filtered[st.session_state.q_idx]
img_meta = find_main_image_meta(q, ALL_IMAGES)

left, right = st.columns([5, 6])
with left:
    st.subheader("🖼️ Hình ảnh bài học")
    if img_meta:
        img_bytes = fetch_image_bytes(img_meta["id"])
        if img_bytes:
            st.image(img_bytes, use_container_width=True)
    else:
        st.caption("Không có ảnh khớp cho câu hỏi này.")

with right:
    st.markdown(f"**Câu {st.session_state.q_idx + 1} / {len(filtered)}** (`{q['uid']}`) • Lớp {q['grade']} • {q['difficulty']} • {q['topic']}")
    st.write(q["question"])
    if q["knowledge_hint"]:
        st.info(f"💡 Tri thức gợi ý: {q['knowledge_hint']}")

    if q["question_type"] == "Đúng / Sai":
        choices = ["Đúng", "Sai"]
        correct_val = normalize_tf(q["answer_full"])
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
            rng = random.Random(st.session_state.q_idx if not shuffle_opts else None)
            if shuffle_opts:
                rng.shuffle(items)
            st.session_state[cache_key] = items
        items = st.session_state[cache_key]
        choices = [f"{letters[i]}. {body}" for i, (body, _) in enumerate(items)]
        correct_val = next((choices[i] for i, (_, ok) in enumerate(items) if ok), q["answer_full"])

    user_choice = st.radio("Chọn đáp án:", choices, index=None, key=f"radio_{q['uid']}_{shuffle_opts}")
    if user_choice:
        if user_choice == correct_val:
            st.success(f"✅ Chính xác! {q['explanation'] or q['short_answer']}")
        else:
            st.error("❌ Chưa chính xác! Hãy thử lại hoặc bấm Xem đáp án.")

    b1, b2, b3 = st.columns(3)
    if b1.button("← Câu trước"):
        st.session_state.q_idx = random.randrange(len(filtered)) if random_q else (st.session_state.q_idx - 1) % len(filtered)
        st.rerun()
    if b2.button("💡 Xem đáp án"):
        st.info(f"Đáp án: {correct_val} — {q['explanation'] or q['short_answer']}")
    if b3.button("Câu tiếp theo →", type="primary"):
        st.session_state.q_idx = random.randrange(len(filtered)) if random_q else (st.session_state.q_idx + 1) % len(filtered)
        st.rerun()

with st.expander("🤖 Hỏi AI về câu hỏi & ảnh hiện tại", expanded=False):
    for role, msg in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(msg)
    prompt = st.chat_input("Nhập câu hỏi về hình ảnh hoặc bài học này...")
    if prompt:
        key = get_secret("GEMINI_API_KEY")
        if not key:
            reply = "⚠️ Chưa cấu hình `GEMINI_API_KEY` trong Secrets."
        else:
            sgk_text = ""
            if S_VEC is not None and S_MAT is not None:
                vec = S_VEC.transform([f"{q['question']} {prompt}".lower()])
                scores = cosine_similarity(vec, S_MAT).flatten()
                best_idx = int(np.argmax(scores))
                if scores[best_idx] > 0.01:
                    sgk_text = SGK_PAGES[best_idx]["text"][:1200]
            try:
                client = genai.Client(api_key=key)
                contents = [
                    f"Đề: {q['question']}\n"
                    f"Gợi ý: {q['knowledge_hint']}\n"
                    f"Giải thích: {q['explanation'] or q['short_answer']}\n"
                    f"SGK: {sgk_text or 'Không có đoạn trích khớp.'}\n"
                    f"Hỏi: {prompt}"
                ]
                if img_meta:
                    img_b = fetch_image_bytes(img_meta["id"])
                    if img_b:
                        contents.append(Image.open(io.BytesIO(img_b)))
                resp = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            "Bạn là trợ giảng Vật lí/KHTN phổ thông (lớp 6-12). "
                            "Ưu tiên dùng thông tin từ đề, gợi ý, giải thích, trích đoạn SGK và ảnh đính kèm. "
                            "Nếu trích đoạn SGK trống nhưng câu hỏi thuộc kiến thức Vật lí/KHTN phổ thông cơ bản "
                            "(ví dụ dụng cụ đo, định luật, khái niệm), vẫn giải thích ngắn gọn, dễ hiểu. "
                            f"Chỉ trả lời '{OOS_PHRASE}' khi người dùng hỏi số liệu, trang sách hoặc nội dung nằm ngoài Vật lí/KHTN."
                        ),
                        temperature=0.2,
                    ),
                )
                reply = (resp.text or "").strip()
            except Exception as e:
                reply = f"❌ Lỗi Gemini API: {e}"
        st.session_state.chat_history.append(("user", prompt))
        st.session_state.chat_history.append(("assistant", reply))
        st.rerun()
