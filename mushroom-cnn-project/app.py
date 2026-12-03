import streamlit as st
import torch
from PIL import Image
import os
import sys

# Добавляем корень проекта в путь для импортов
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.model import MushroomClassifier
from src.dataset_loader import get_transforms

# Запуск: streamlit run app.py

MUSHROOM_NAMES_RU = {
    "Agaricus_arvensis": "Шампиньон полевой",
    "Amanita_muscaria": "Мухомор красный",
    "Armillaria_mellea": "Опёнок осенний",
    "Boletus_edulis": "Белый гриб (Боровик)",
    "Cantharellus_cibarius": "Лисичка настоящая",
    "Collybia_nuda": "Рядовка фиолетовая (Голубая ножка)",
    "Cortinarius_rubellus": "Паутинник кроваво-красный",
    "Hericium_erinaceus": "Ежовик гребенчатый",
    "Lactarius_deliciosus": "Рыжик еловый",
    "Leccinum_aurantiacum": "Подосиновик красный",
    "Leccinum_scabrum": "Подберёзовик обыкновенный",
    "Lycoperdon_perlatum": "Дождевик шиповатый",
    "Macrolepiota_procera": "Зонтик пёстрый",
    "Morchella_esculenta": "Сморчок обыкновенный",
    "Phallus_indusiatus": "Весёлка сетчатая",
    "Pleurotus_ostreatus": "Вёшенка устричная",
    "Russula_emetica": "Сыроежка рвотная",
    "Stropharia_rugosoannulata": "Кольцевик морщинистый",
    "Suillus_luteus": "Маслёнок настоящий",
    "Tricholoma_arvernense": "Рядовка арвернская",
    "Tylopilus_felleus": "Жёлчный гриб",
    "Xerocomus_subtomentosus": "Моховик зелёный"
}

MUSHROOM_EDIBILITY = {
    "Agaricus_arvensis": ("✅ Съедобен", "green"),
    "Amanita_muscaria": ("☠️ ЯДОВИТ", "red"),
    "Armillaria_mellea": ("✅ Съедобен (требует термообработки)", "green"),
    "Boletus_edulis": ("✅ Съедобен (высшая категория)", "green"),
    "Cantharellus_cibarius": ("✅ Съедобен", "green"),
    "Collybia_nuda": ("✅ Съедобен", "green"),
    "Cortinarius_rubellus": ("☠️ СМЕРТЕЛЬНО ЯДОВИТ", "red"),
    "Hericium_erinaceus": ("✅ Съедобен", "green"),
    "Lactarius_deliciosus": ("✅ Съедобен", "green"),
    "Leccinum_aurantiacum": ("✅ Съедобен", "green"),
    "Leccinum_scabrum": ("✅ Съедобен", "green"),
    "Lycoperdon_perlatum": ("✅ Съедобен (молодой)", "green"),
    "Macrolepiota_procera": ("✅ Съедобен", "green"),
    "Morchella_esculenta": ("✅ Съедобен (требует термообработки)", "green"),
    "Phallus_indusiatus": ("✅ Съедобен (молодой)", "green"),
    "Pleurotus_ostreatus": ("✅ Съедобен", "green"),
    "Russula_emetica": ("⚠️ Несъедобен (слабоядовит)", "orange"),
    "Stropharia_rugosoannulata": ("✅ Съедобен", "green"),
    "Suillus_luteus": ("✅ Съедобен", "green"),
    "Tricholoma_arvernense": ("✅ Съедобен", "green"),
    "Tylopilus_felleus": ("❌ Несъедобен (горький)", "orange"),
    "Xerocomus_subtomentosus": ("✅ Съедобен", "green")
}

# Функция для безопасного получения русского названия
def get_ru_name(latin_name):
    return MUSHROOM_NAMES_RU.get(latin_name, latin_name.replace("_", " ").title())

# --- КОНФИГУРАЦИЯ СТРАНИЦЫ ---
st.set_page_config(page_title="Классификатор грибов", page_icon="🍄", layout="wide")
st.title("🍄 Распознавание видов грибов (CNN)")
st.markdown("""
Загрузите изображение гриба для классификации. 
Поддерживаются форматы: **JPG, PNG, JPEG, WEBP**.
""")

# --- БОКОВАЯ ПАНЕЛЬ: ВЫБОР ЧЕКПОИНТА И ИНФОРМАЦИЯ О МОДЕЛИ ---
st.sidebar.header("⚙️ Настройки модели")

checkpoint_dir = "checkpoints"
if not os.path.exists(checkpoint_dir):
    st.error(f"Папка '{checkpoint_dir}' не найдена! Сначала обучите модель.")
    st.stop()

# Получаем список доступных чекпоинтов
checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')])

if not checkpoints:
    st.warning("В папке checkpoints нет сохраненных моделей.")
    st.stop()

# Выбор чекпоинта (требование методички)
selected_checkpoint = st.sidebar.selectbox(
    "Выберите состояние модели:",
    checkpoints,
    index=0 if "best_checkpoint.pth" not in checkpoints else checkpoints.index("best_checkpoint.pth")
)


# Загрузка модели при выборе чекпоинта
@st.cache_resource
def load_model(checkpoint_path):
    """Загружает модель и метаданные из чекпоинта"""
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
    num_classes = checkpoint.get('num_classes', 22)

    model = MushroomClassifier(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, checkpoint


model, checkpoint_data = load_model(os.path.join(checkpoint_dir, selected_checkpoint))

# Отображение подробной информации о модели (требование методички)
st.sidebar.subheader("📊 Информация о модели")
model_info = model.get_model_info()
for key, value in model_info.items():
    st.sidebar.text(f"{key}: {value}")

st.sidebar.text(f"Эпоха чекпоинта: {checkpoint_data.get('epoch', 'N/A')}")
st.sidebar.text(f"Val Loss: {checkpoint_data.get('loss', 'N/A'):.4f}")

# Классы модели
classes = sorted(os.listdir("data/train"))
st.sidebar.subheader(f"🗂️ Доступные классы ({len(classes)})")
st.sidebar.write(", ".join(classes[:5]) + ("..." if len(classes) > 5 else ""))

# --- ОСНОВНАЯ ОБЛАСТЬ: ЗАГРУЗКА И КЛАССИФИКАЦИЯ ---
uploaded_file = st.file_uploader(
    "Загрузите изображение гриба",
    type=["png", "jpg", "jpeg", "webp"]  # Поддержка WebP (требование преподавателя)
)

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🖼️ Исходное изображение")
        image = Image.open(uploaded_file).convert("RGB")  # Конвертация RGB для WebP с альфа-каналом
        st.image(image, use_column_width=True)

    with col2:
        st.subheader("🔮 Результат классификации")

        st.warning("""
        ⚠️ **Важное предупреждение!** 
        Данное приложение предназначено исключительно для образовательных целей 
        и демонстрации работы свёрточных нейронных сетей. 
        Не используйте результаты классификации для определения съедобности грибов! 
        При сборе грибов всегда консультируйтесь с опытными микологами.
        """)

        # Предобработка изображения
        transform = get_transforms()
        input_tensor = transform(image).unsqueeze(0)  # Добавляем batch dimension

        # Предсказание
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)

        # Топ-5 предсказаний
        top5_prob, top5_idx = torch.topk(probabilities, 5)

        # Отображение точности предсказания (требование методички)
        predicted_class = classes[top5_idx[0]]
        ru_name = get_ru_name(predicted_class)
        confidence = top5_prob[0].item() * 100

        edibility_text, edibility_color = MUSHROOM_EDIBILITY.get(predicted_class, ("Неизвестно", "gray"))

        col_a, col_b = st.columns([2, 1])

        with col_a:
            st.subheader(ru_name)
            st.caption(f"Латинское название: *{predicted_class}*")
        with col_b:
            if edibility_color == "red":
                st.error(edibility_text)
            elif edibility_color == "orange":
                st.warning(edibility_text)
            else:
                st.success(edibility_text)

        st.progress(confidence / 100)
        st.caption(f"Уверенность: {confidence:.2f}%")

        st.divider()
        st.write("**Топ-5 наиболее вероятных классов:**")
        for i in range(5):
            cls_name = classes[top5_idx[i]].replace("_", " ").title()
            prob = top5_prob[i].item() * 100
            st.text(f"{i + 1}. {get_ru_name(cls_name)}: {prob:.2f}%")

else:
    st.info("👆 Загрузите изображение выше, чтобы начать классификацию")