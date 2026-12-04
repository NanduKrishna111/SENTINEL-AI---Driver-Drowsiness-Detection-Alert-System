import json

from django.http import JsonResponse
from django.shortcuts import render

from .models import ChatLog
from .rag_engine import ask


def index(request):
    return render(request, "chat/index.html")


def chat_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)
    try:
        data = json.loads(request.body)
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid request"}, status=400)

    question = str(data.get("question", "")).strip()
    if not question or len(question) > 500:
        return JsonResponse({"error": "Please type a question (max 500 characters)."}, status=400)

    answer, hits = ask(question)
    clauses = [{"clause": r["clause"], "score": round(s, 2)} for r, s in hits]
    ChatLog.objects.create(
        question=question,
        answer=answer,
        clauses=", ".join(c["clause"] for c in clauses),
    )
    return JsonResponse({"answer": answer, "clauses": clauses})