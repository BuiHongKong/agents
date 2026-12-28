import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

openai = OpenAI()
deepseek = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

TOPIC = "AI and society"


def ask(client, model, prompt, **kwargs):
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        **kwargs,
    )
    return response.choices[0].message.content


def main():
    question = ask(openai, "gpt-6-luna", f"""
Please come up with a challenging, nuanced question about {TOPIC} with a succinct answer,
that I can ask a number of LLMs to evaluate their intelligence.
Not a mathematical puzzle, but more of a thought-provoking question that requires intelligent insight.
Include in your question that the answer must be short.
Answer only with the question, no explanation.
""")
    print(f"Question:\n{question}\n")

    competitors = [
        (openai, "gpt-6-luna", {"reasoning_effort": "medium"}),
        (deepseek, "deepseek-flash", {}),
    ]
    answers = [ask(client, model, question, **kwargs) for client, model, kwargs in competitors]

    for (_, model, _), answer in zip(competitors, answers):
        print(f"{model}:\n{answer}\n")

    together = "".join(
        f"# Response from competitor {i}\n\n{answer}\n\n"
        for i, answer in enumerate(answers, start=1)
    )
    judge = f"""You are judging a competition between {len(competitors)} competitors.
Each model has been given this question:

{question}

Your job is to evaluate each response for clarity and strength of argument, and rank them in order of best to worst.
Respond with JSON, and only JSON, with the following format:
{{"results": ["best competitor number", "second best competitor number", ...]}}

Here are the responses from each competitor:

{together}
Now respond with the JSON with the ranked order of the competitors, nothing else. Do not include markdown formatting or code blocks."""

    results = json.loads(ask(openai, "gpt-6-luna", judge))
    for rank, number in enumerate(results["results"], start=1):
        print(f"Rank {rank}: {competitors[int(number) - 1][1]}")


if __name__ == "__main__":
    main()