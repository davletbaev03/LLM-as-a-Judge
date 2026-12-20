import json
import re
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="LLM-as-a-Judge", page_icon="⚖️", layout="wide")

st.title("⚖️ Сравнение ответов LLM")
st.caption("DeepSeek и GigaChat отвечают на один запрос. DeepSeek оценивает ответы по единой рубрике.")

with st.sidebar:
    st.header("Подключение API")
    deepseek_key = st.text_input(
        "DeepSeek API key",
        value=st.secrets.get("DEEPSEEK_API_KEY", ""),
        type="password",
        help="Ключ DeepSeek. Можно задать в Streamlit Secrets.",
    )
    giga_key = st.text_input(
        "GigaChat AI Studio API key",
        value=st.secrets.get("GIGA_API_KEY", ""),
        type="password",
        help="Ключ именно GigaChat AI Studio, не классический OAuth-ключ GigaChat.",
    )
    st.divider()
    deepseek_model = st.text_input("Модель DeepSeek", value="deepseek-chat")
    giga_model_override = st.text_input(
        "Модель GigaChat (необязательно)",
        value="",
        placeholder="Оставь пустым для автоматического выбора",
    )
    st.caption("Ключи не сохраняются в коде приложения.")

prompt = st.text_area(
    "Запрос для обеих моделей",
    height=130,
    placeholder="Например: Объясни разницу между TCP и UDP простыми словами и приведи пример...",
)

WEIGHTS = {
    "Точность": 0.40,
    "Полнота": 0.25,
    "Понятность": 0.20,
    "Следование инструкции": 0.15,
}

def make_client(key, base_url):
    return OpenAI(api_key=key, base_url=base_url, timeout=90.0, max_retries=1)

def get_giga_model(client):
    if giga_model_override.strip():
        return giga_model_override.strip()
    models = client.models.list()
    ids = [m.id for m in models.data]
    if not ids:
        raise RuntimeError("GigaChat AI Studio не вернул список доступных моделей.")
    # Не выбираем embedding-модели для генерации текста.
    chat_ids = [model_id for model_id in ids if "embed" not in model_id.lower()]
    return chat_ids[0] if chat_ids else ids[0]

def ask_model(client, model, prompt):
    result = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return result.choices[0].message.content or ""

def extract_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError("Судья вернул ответ не в формате JSON. Попробуй повторить запрос.")
        return json.loads(match.group(0))

def judge_answers(client, model, prompt, answer_a, answer_b):
    rubric = """
Оцени два ответа на запрос пользователя. Ответ A и Ответ B анонимны: не пытайся угадывать модели.
Используй ТОЛЬКО четыре критерия и веса:
1. Точность — 40%
2. Полнота — 25%
3. Понятность — 20%
4. Следование инструкции — 15%

Для каждого критерия поставь каждому ответу целое число от 0 до 5.
Итоговый балл каждого ответа вычисли по формуле:
(точность/5*40) + (полнота/5*25) + (понятность/5*20) + (следование инструкции/5*15).
Итог — число от 0 до 100.

Верни только корректный JSON следующей структуры:
{
  "scores": {
    "A": {
      "Точность": 0,
      "Полнота": 0,
      "Понятность": 0,
      "Следование инструкции": 0,
      "Итог": 0
    },
    "B": {
      "Точность": 0,
      "Полнота": 0,
      "Понятность": 0,
      "Следование инструкции": 0,
      "Итог": 0
    }
  },
  "analysis": {
    "A": {"strengths": ["..."], "errors": ["..."]},
    "B": {"strengths": ["..."], "errors": ["..."]}
  },
  "comparison": "Краткое содержательное сравнение ответов.",
  "winner": "A или B или Ничья",
  "reason": "Почему выбран этот результат."
}
Не добавляй других критериев. Не завышай баллы без оснований. Если утверждение нельзя проверить из контекста, отмечай неопределённость.
"""
    content = f"""ЗАПРОС ПОЛЬЗОВАТЕЛЯ:
{prompt}

ОТВЕТ A:
{answer_a}

ОТВЕТ B:
{answer_b}

{rubric}"""
    result = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Ты независимый и строгий оценщик качества ответов LLM. Следуй заданной рубрике буквально."},
            {"role": "user", "content": content},
        ],
        temperature=0,
    )
    return extract_json(result.choices[0].message.content or "")

def weighted_score(scores):
    return round(sum((float(scores[k]) / 5.0) * w * 100 for k, w in WEIGHTS.items()), 1)

if st.button("Сравнить ответы", type="primary", disabled=not prompt.strip()):
    if not deepseek_key or not giga_key:
        st.error("Введи оба API-ключа в боковой панели.")
    else:
        try:
            with st.spinner("Подключаемся к моделям..."):
                ds_client = make_client(deepseek_key, "https://api.deepseek.com")
                giga_client = make_client(giga_key, "https://api.aistudio.giga.chat/v1")
                giga_model = get_giga_model(giga_client)

            st.caption(f"Модели: DeepSeek `{deepseek_model}` · GigaChat `{giga_model}`")
            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Ответ A · DeepSeek")
                with st.spinner("DeepSeek формирует ответ..."):
                    answer_a = ask_model(ds_client, deepseek_model, prompt)
                st.markdown(answer_a)
            with col_b:
                st.subheader("Ответ B · GigaChat")
                with st.spinner("GigaChat формирует ответ..."):
                    answer_b = ask_model(giga_client, giga_model, prompt)
                st.markdown(answer_b)

            with st.spinner("DeepSeek оценивает ответы по рубрике..."):
                verdict = judge_answers(ds_client, deepseek_model, prompt, answer_a, answer_b)

            st.divider()
            st.header("Оценка LLM-as-a-Judge")
            scores = verdict["scores"]
            # Пересчитываем итоги самостоятельно, чтобы весовая формула была соблюдена.
            for label in ("A", "B"):
                scores[label]["Итог"] = weighted_score(scores[label])

            score_cols = st.columns(2)
            for i, label in enumerate(("A", "B")):
                with score_cols[i]:
                    st.subheader(f"Ответ {label}")
                    st.metric("Итоговый балл", f'{scores[label]["Итог"]} / 100')
                    rows = []
                    for criterion, weight in WEIGHTS.items():
                        rows.append({
                            "Критерий": criterion,
                            "Вес": f"{int(weight*100)}%",
                            "Балл": f'{scores[label][criterion]} / 5',
                        })
                    st.table(rows)
                    details = verdict.get("analysis", {}).get(label, {})
                    st.markdown("**Сильные стороны**")
                    for item in details.get("strengths", []):
                        st.markdown(f"- {item}")
                    st.markdown("**Ошибки и недостатки**")
                    errors = details.get("errors", [])
                    if errors:
                        for item in errors:
                            st.markdown(f"- {item}")
                    else:
                        st.markdown("- Существенные недостатки не указаны.")

            st.subheader("Сравнение")
            st.write(verdict.get("comparison", ""))
            winner = verdict.get("winner", "Не определён")
            st.subheader(f"Победитель: {winner}")
            st.write(verdict.get("reason", ""))
            st.caption("Оценка является результатом работы LLM-судьи, а не объективной гарантией качества.")
        except Exception as e:
            st.error(f"Не удалось завершить сравнение: {e}")
            st.info("Проверь ключи, доступность моделей и лимиты API. Сам ключ сюда не отправляй.")
