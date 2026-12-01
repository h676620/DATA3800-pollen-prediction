from nicegui import ui
from bir_genai import get_forecast


def send_message():
    message = user_input.value.strip()

    if not message:
        return

    try:
        answer = get_forecast(message)

        result_text.set_content(answer)
        result_text.set_visibility(True)

        user_input.value = ""

    except Exception as error:
        result_text.set_content(f"**Feil:** {error}")
        result_text.set_visibility(True)


ui.add_head_html("""
<style>
body {
    background: #f5f7fa;
}

.main-card {
    width: 100%;
    max-width: 650px;
    padding: 32px;
    border-radius: 18px;
}
</style>
""")


with ui.column().classes(
    "w-full items-center justify-center min-h-screen"
):

    with ui.card().classes(
        "main-card shadow-lg"
    ):

        ui.label(
            "Pollenassistent Zürich"
        ).classes(
            "text-3xl font-bold"
        )

        ui.label(
            "Spør om predikert bjørke- eller gresspollen for en dato."
        ).classes(
            "text-gray-600 mb-4"
        )

        user_input = ui.input(
            label="Skriv spørsmålet ditt",
            placeholder="For eksempel: Gress 12.05.2026"
        ).classes(
            "w-full"
        )

        ui.button(
            "Finn pollenprognose",
            on_click=send_message
        ).classes(
            "w-full mt-3"
        )

        result_text = ui.markdown().classes(
            "w-full mt-6 text-lg"
        )

        result_text.set_visibility(False)


ui.run()