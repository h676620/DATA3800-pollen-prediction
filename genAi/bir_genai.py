import requests
from google import genai
from google.genai import types
from pydantic import BaseModel

SERVICE = "http://127.0.0.1:8000"
MODEL = "gemini-3.5-flash-lite"


class PollenRequest(BaseModel):
    today_date: str | None = None
    pollen_type: str | None = None
    question: str | None = None


client = genai.Client(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=5)
    )
)


# Config for å tolke brukerens spørsmål
config = types.GenerateContentConfig(
    system_instruction=(
        "Hent ut dato og pollentype som brukeren oppgir. "
        "Datoformatet skal være DD.MM.YYYY, for eksempel 12.04.2025. "
        "Støttede pollentyper er Bjørk og Gress. "
        "Ikke finn på opplysninger. Hvis dato eller pollentype mangler, "
        "still ett kort spørsmål om én manglende opplysning. "
        "Hvis input er måned og år med pollentype, be om full dato på nytt. "
        "Hvis forrige svar hadde en type pollen og neste input kun er en ny "
        "type pollen, ikke fyll ut med forrige datoinfo. Be om full dato på nytt. "
        "Hvis dato mangler dag, måned og/eller år, ikke legg inn opplysninger "
        "basert på tidligere informasjon. "
        "For eksempel hvis forrige år er 2025 og dato er 4.4, "
        "ikke fyll det ut med 2025. Be om full dato på nytt. "
        "For hver datainnhenting, hvis det tar 3 eller flere input for å fylle "
        "dato, sjekk om du har spurt om pollentype tidligere, og spør om "
        "pollentype på nytt. "
        "Når begge er oppgitt, skal question være null. "
        "Behold opplysninger fra tidligere meldinger i samtalen."
    ),
    response_mime_type="application/json",
    response_schema=PollenRequest,
)


history = []


def generate_answer(pollen_type: str, date: str, level: str) -> str:
    prompt = (
        f"Du er en pollenassistent for Zürich.\n"
        f"Pollentype: {pollen_type}\n"
        f"Dato: {date}\n"
        f"Predikert pollennivå: {level}\n\n"

        "Forklar resultatet kort og naturlig på norsk. "
        "Fortell tydelig hvilken pollentype, dato og hvilket nivå som er predikert. "

        "Hvis nivået er HIGH og brukeren kan være pollenallergisk, "
        "gi 1–2 korte, generelle råd for å redusere eksponering, "
        "for eksempel å begrense tid utendørs, holde vinduer lukket "
        "eller skifte klær etter å ha vært ute. "
        "Hvis du gir råd, skal rådene alltid stå som en Markdown-punktliste. "
        "Det må være en tom linje før punktlisten, og hvert råd må starte på en ny linje med '- '. "
        "Bruk aldri bindestrekene inne i et vanlig avsnitt. "
        "For eksempel:\n\n"
        "- Begrens tiden du tilbringer utendørs.\n"
        "- Hold vinduene lukket.\n"

        "Hvis nivået er MEDIUM, kan du nevne at pollenallergikere "
        "kan oppleve symptomer og bør være oppmerksomme på eksponering. "

        "Hvis nivået er LOW eller NONE, forklar kort at den predikerte "
        "pollenbelastningen er lav eller fraværende. "

        "Ikke gi diagnose, personlig medisinsk behandling eller finn på "
        "opplysninger som ikke finnes i dataene. "
        "Gjør det tydelig at dette er en modellprediksjon."
    )

    reply = client.models.generate_content(
        model=MODEL,
        contents=prompt,
    )

    return reply.text


def get_forecast(message: str):
    history.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=message)],
        )
    )

    reply = client.models.generate_content(
        model=MODEL,
        contents=history,
        config=config,
    )

    history.append(reply.candidates[0].content)

    pollen_request = PollenRequest.model_validate_json(reply.text)

    # Hvis Gemini trenger mer informasjon,
    # returnerer vi spørsmålet Gemini selv genererte.
    if (
        pollen_request.question
        or pollen_request.today_date is None
        or pollen_request.pollen_type is None
    ):
        return pollen_request.question or "Jeg trenger litt mer informasjon."

    response = requests.post(
        f"{SERVICE}/predict",
        json={
            "today_date": pollen_request.today_date,
            "pollen_type": pollen_request.pollen_type,
        },
        timeout=10,
    )

    response.raise_for_status()

    answer = response.json()

    pollen_type = answer["pollen_type"]
    date = answer["forecast"]["Dato"][0]
    level = answer["forecast"]["Pollen-nivå"][0]

    # Gemini lager det endelige svaret
    return generate_answer(
        pollen_type=pollen_type,
        date=date,
        level=level,
    )


if __name__ == "__main__":
    print(
        "Skriv inn dato og pollentype, "
        "for eksempel «Bjørk 12.04.2025»."
    )
    print("Trykk Enter på en tom linje for å avslutte.\n")

    while True:
        message = input("du: ")

        if not message.strip():
            break

        answer = get_forecast(message)

        print("bot:", answer)
        print()