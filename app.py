"""Streamlit user interface. Start it with: streamlit run app.py"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from localrag.assistant import Answer, Assistant
from localrag.config import Settings
from localrag.documents import DocumentError
from localrag.llm import LocalModel, ModelError
from localrag.store import Store

EXAMPLES = sorted((Path(__file__).parent / "examples").glob("ornek_*"))
ORIGIN = {
    "computed": "🧮 Tablo satırları sayıldı, dil modeli kullanılmadı.",
    "model": "💬 Aşağıdaki kayıt ve metinlere göre yerel dil modeli yazdı.",
}


@st.cache_resource
def open_store(path: str) -> Store:
    return Store(path)


@st.cache_resource
def open_assistant(base_url: str, embed_model: str, chat_model: str, db_path: str) -> Assistant:
    return Assistant(open_store(db_path), LocalModel(Settings(base_url, embed_model, chat_model, db_path)))


def show(answer: Answer) -> None:
    st.write(answer.text)
    if answer.how in ORIGIN:
        st.caption(ORIGIN[answer.how])
    # Records are short, so they are always visible: the reader can check the reply at a glance.
    if records := [hit.chunk.fields for hit in answer.hits if hit.chunk.fields]:
        st.dataframe(records, hide_index=True)
    if passages := [hit for hit in answer.hits if not hit.chunk.fields]:
        with st.expander(f"Bakılan metin parçaları ({len(passages)})"):
            for hit in passages:
                st.caption(f"{hit.chunk.source} · kelime {hit.keyword:.1f} · anlam {hit.cosine:.2f}")
                st.write(hit.chunk.content)


def add_files(assistant: Assistant, files: list[tuple[str, bytes]]) -> None:
    """Add each file. The results are kept in the session, because the page reloads afterwards."""
    bar = st.progress(0.0)
    for name, data in files:
        try:
            n = assistant.add_file(name, data, lambda share, name=name: bar.progress(share, text=f"{name} işleniyor"))
        except (DocumentError, ModelError) as error:
            st.session_state.notices.append(("error", str(error)))
            continue
        if n:
            st.session_state.notices.append(("success", f"{name}: {n} parça eklendi."))
        else:
            st.session_state.notices.append(("warning", f"{name}: metin bulunamadı. Taranmış bir PDF olabilir."))
    st.rerun()


def sidebar() -> Assistant:
    settings = Settings()
    with st.sidebar:
        with st.expander("Model sunucusu", expanded=False):
            settings.base_url = st.text_input("Adres", settings.base_url)
            settings.chat_model = st.text_input("Sohbet modeli", settings.chat_model)
            settings.embed_model = st.text_input("Gömme modeli", settings.embed_model)
        if not settings.is_local:
            st.warning("Bu sunucu bilgisayarında değil. Belgelerin metni oraya gönderilir.")
        assistant = open_assistant(settings.base_url, settings.embed_model, settings.chat_model, settings.db_path)

        st.header("Belge ekle")
        with st.form("upload", clear_on_submit=True, border=False):
            files = st.file_uploader("PDF ya da TXT", type=["pdf", "txt"], accept_multiple_files=True)
            st.caption("Aynı adlı belge yenisiyle değiştirilir.")
            if st.form_submit_button("Ekle") and files:
                add_files(assistant, [(f.name, f.getvalue()) for f in files])
        with st.form("note", clear_on_submit=True, border=False):
            note = st.text_area("Elle not ekle")
            if st.form_submit_button("Notu kaydet") and note.strip():
                try:
                    assistant.add_note(note)
                    st.session_state.notices.append(("success", "Not eklendi."))
                except ModelError as error:
                    st.session_state.notices.append(("error", str(error)))
                st.rerun()

        sources = assistant.store.sources()
        st.header("Belgeler")
        if not sources:
            st.caption("Henüz belge yok.")
            if EXAMPLES and st.button("Uydurma örnek dosyaları ekle"):
                add_files(assistant, [(p.name, p.read_bytes()) for p in EXAMPLES])
        for source, n in sources.items():
            text, button = st.columns([4, 1])
            text.write(f"{source}  \n:gray[{n} parça]")
            if button.button("Sil", key=f"delete {source}", type="tertiary"):
                assistant.store.delete(source)
                st.rerun()
    return assistant


st.set_page_config(page_title="Yerel Belge Asistanı", page_icon="📄")
st.session_state.setdefault("notices", [])
st.session_state.setdefault("messages", [])

assistant = sidebar()

st.title("Yerel Belge Asistanı")
st.caption("PDF tablolarına ve metinlere Türkçe soru sor. Cevapları kendi bilgisayarındaki model yazar.")
while st.session_state.notices:
    kind, text = st.session_state.notices.pop(0)
    {"success": st.success, "warning": st.warning, "error": st.error}[kind](text)

for question, answer in st.session_state.messages:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        show(answer)

if question := st.chat_input("Belgeler hakkında soru sor"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Belgelerde aranıyor"):
                answer = assistant.ask(question)
        except ModelError as error:
            st.error(str(error))
        else:
            show(answer)
            st.session_state.messages.append((question, answer))
