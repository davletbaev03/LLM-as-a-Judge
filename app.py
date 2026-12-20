import json
import re
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="LLM-as-a-Judge Demo", page_icon="⚖️", layout="wide")

WEIGHTS = {
    "Точность": 40,
    "Полнота": 25,
    "Понятность": 20,
    "Следование инструкции": 15,
}

st.title("⚖️ LLM-as-a-Judge")
st.caption("Сравнение двух моделей и оценка ответов третьей моделью")

with st.sidebar:
    st.header("Подключение моделей")
    st.caption("Для каждого участника укажи API-ключ, Base URL и точный ID модели. Поддерживаются OpenAI-совместимые API.")

    with st.expander("Модель A", expanded=True):
        a_key = st.text_input("API-ключ A", type="password", key="a_key")
        a_url = st.text_input("Base URL A", value="https://api.groq.com/openai/v1", key="a_url")
        a_model = st.text_input("Модель A", value="llama-3.3-70b-versatile", key="a_model")

    with st.expander("Модель B", expanded=True):
        b_key = st.text_input("API-ключ B", type="password", key="b_key")
        b_url = st.text_input("Base URL B", value="https://api.aistudio.giga.chat/v1", key="b_url")
        b_model = st.text_input("Модель B", value="", placeholder="Точный ID модели из списка провайдера", key="b_model")

    with st.expander("Модель-судья", expanded=True):
        j_key = st.text_input("API-ключ судьи", type="password", key="j_key")
        j_url = st.text_input("Base URL судьи", value="https://api.groq.com/openai/v1", key="j_url")
        j_model = st.text_input("Модель-судья", value="llama-3.3-70b-versatile", key="j_model")

    st.divider()
    st.caption("Ключи используются только для запросов из текущей сессии и не записываются в исходный код.")

prompt = st.text_area("Запрос для обеих моделей", height=130, placeholder="Например: Объясни разницу между TCP и UDP простыми словами и приведи по одному примеру использования.")
run = st.button("Запустить сравнение", type="primary", use_container_width=True)

def get_client(api_key, base_url):
    if not api_key.strip():
        raise ValueError("Не введён API-ключ.")
    if not base_url.strip():
        raise ValueError("Не указан Base URL.")
    return OpenAI(api_key=api_key.strip(), base_url=base_url.strip().rstrip("/"))

def ask_model(api_key, base_url, model, user_prompt):
    if not model.strip():
        raise ValueError("Не указано название модели.")
    client = get_client(api_key, base_url)
    result = client.chat.completions.create(
        model=model.strip(),
        messages=[{"role": "user", "content": user_prompt}],
        temperature=0.7,
    )
    return result.choices[0].message.content or "(Модель вернула пустой ответ.)"

def extract_json(raw):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError("Судья вернул ответ не в формате JSON. Попробуй другую модель-судью.")

def judge_answers(api_key, base_url, model, original_prompt, answer_a, answer_b):
    rubric = "\n".join(f"- {name}: вес {weight}%, оценка от 0 до 5" for name, weight in WEIGHTS.items())
    system = f"""
Ты — беспристрастный оценщик ответов языковых моделей. Оцени два ответа на исходный запрос.
Не пытайся угадать, какая модель создала ответ. Оценивай только содержание.
Рубрика (не добавляй другие критерии):
{rubric}

Для каждого критерия поставь целое число от 0 до 5 для ответа A и ответа B.
Итоговый балл каждого ответа вычисли по формуле:
сумма(оценка критерия / 5 * вес критерия), максимум 100.
Выбери победителя: "A", "B" или "Ничья".
Верни только корректный JSON следующей структуры:
{{
  "scores": {{
    "A": {{"Точность": 0, "Полнота": 0, "Понятность": 0, "Следование инструкции": 0}},
    "B": {{"Точность": 0, "Полнота": 0, "Понятность": 0, "Следование инструкции": 0}}
  }},
  "strengths": {{"A": "...", "B": "..."}},
  "errors": {{"A": "...", "B": "..."}},
  "comparison": "...",
  "winner": "A",
  "reason": "..."
}}
"""
    user = f"""ИСХОДНЫЙ ЗАПРОС:
{original_prompt}

ОТВЕТ A:
{answer_a}

ОТВЕТ B:
{answer_b}
"""
    client = get_client(api_key, base_url)
    result = client.chat.completions.create(
        model=model.strip(),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.1,
    )
    return extract_json(result.choices[0].message.content or "")

def weighted_score(scores):
    total = 0.0
    for criterion, weight in WEIGHTS.items():
        value = max(0, min(5, int(scores[criterion])))
        total += value / 5 * weight
    return round(total, 1)

if run:
    if not prompt.strip():
        st.warning("Сначала введи запрос.")
        st.stop()
    missing = []
    for label, key, url, model in [
        ("Модель A", a_key, a_url, a_model),
        ("Модель B", b_key, b_url, b_model),
        ("Судья", j_key, j_url, j_model),
    ]:
        if not key.strip() or not url.strip() or not model.strip():
            missing.append(label)
    if missing:
        st.error("Заполни API-ключ, Base URL и модель для: " + ", ".join(missing))
        st.stop()

    try:
        with st.spinner("Модель A генерирует ответ..."):
            answer_a = ask_model(a_key, a_url, a_model, prompt)
        with st.spinner("Модель B генерирует ответ..."):
            answer_b = ask_model(b_key, b_url, b_model, prompt)

        left, right = st.columns(2)
        with left:
            st.subheader("Ответ A")
            st.markdown(answer_a)
        with right:
            st.subheader("Ответ B")
            st.markdown(answer_b)

        with st.spinner("Модель-судья оценивает ответы..."):
            verdict = judge_answers(j_key, j_url, j_model, prompt, answer_a, answer_b)

        st.divider()
        st.header("Вердикт судьи")
        scores = verdict["scores"]
        score_a = weighted_score(scores["A"])
        score_b = weighted_score(scores["B"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Итог A", f"{score_a}/100")
        c2.metric("Итог B", f"{score_b}/100")
        winner = verdict.get("winner", "Ничья")
        c3.metric("Победитель", {"A": "Ответ A", "B": "Ответ B", "Ничья": "Ничья"}.get(winner, winner))

        table = []
        for criterion, weight in WEIGHTS.items():
            table.append({
                "Критерий": criterion,
                "Вес": f"{weight}%",
                "Ответ A": f'{scores["A"][criterion]}/5',
                "Ответ B": f'{scores["B"][criterion]}/5',
            })
        st.subheader("Оценки по рубрике")
        st.table(table)

        x, y = st.columns(2)
        with x:
            st.subheader("Сильные стороны A")
            st.write(verdict.get("strengths", {}).get("A", "—"))
            st.subheader("Ошибки A")
            st.write(verdict.get("errors", {}).get("A", "—"))
        with y:
            st.subheader("Сильные стороны B")
            st.write(verdict.get("strengths", {}).get("B", "—"))
            st.subheader("Ошибки B")
            st.write(verdict.get("errors", {}).get("B", "—"))

        st.subheader("Сравнение")
        st.write(verdict.get("comparison", "—"))
        st.subheader("Почему выбран этот ответ")
        st.write(verdict.get("reason", "—"))

    except Exception as exc:
        st.error(f"Не удалось завершить сравнение: {exc}")
        st.info("Проверь API-ключ, Base URL, точный ID модели, доступность модели и лимиты провайдера.")
else:
    st.info("Заполни настройки трёх подключений слева, введи запрос и нажми «Запустить сравнение».")
