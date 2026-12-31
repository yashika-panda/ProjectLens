"""Fictional example project documents. Not the applicant's past work."""
DOCUMENTS = [
    {"id":"campus","title":"Campus Helpdesk | Architecture","text":"""Project Campus Helpdesk: a reference design for a student support assistant. It answers campus service questions from knowledge-base articles rather than sending requests directly to administrators.

Architecture: documents are normalized and split into overlapping chunks, then indexed for retrieval. A question retrieves the most relevant passages. The generation stage is given only those passages and returns an answer with citation identifiers.

Privacy and deployment: student IDs and personal records are excluded from the corpus. The prototype runs locally; production would require authenticated access, encrypted transport, and a retention policy."""},
    {"id":"library","title":"Library Discovery | Search and Metrics","text":"""Project Library Discovery: a reference design for finding course materials in a university library catalogue. The dataset contains book titles, short descriptions, and course keywords.

Retrieval baseline: use TF-IDF vectors and cosine similarity to rank passages. Word features match exact terms; character n-grams help with slightly different spellings. For larger corpora, compare this baseline with dense embeddings.

Evaluation: measure Recall@k for the fraction of relevant passages retrieved and reciprocal rank for the position of the first relevant item. Test on a curated set of questions and manually identified source passages. Record query latency alongside retrieval quality."""},
    {"id":"incident","title":"Incident Triage | Reliability Guide","text":"""Project Incident Triage: a reference design for answering developer questions about service incidents from engineering runbooks. The document assistant does not execute operational commands.

Runbook procedure: determine which service is affected, check the health endpoint and recent deployment notes, and verify whether the error is reproducible. If evidence is insufficient, escalate to the on-call engineer instead of inventing a root cause.

Quality safeguards: maintain source attribution for every answer, refuse unsupported questions, and log retrieval latency without storing sensitive ticket contents. Keep retrieved documents separate from system instructions to mitigate prompt injection."""},
]
EVAL_CASES = [
 {"question":"How does Campus Helpdesk protect personal student information?","relevant":["campus"],"answerable":True},
 {"question":"What does Campus Helpdesk do before generating an answer?","relevant":["campus"],"answerable":True},
 {"question":"Which vector retrieval method does Library Discovery use?","relevant":["library"],"answerable":True},
 {"question":"How are search results evaluated with reciprocal rank and recall?","relevant":["library"],"answerable":True},
 {"question":"What steps belong in the incident runbook procedure?","relevant":["incident"],"answerable":True},
 {"question":"How does Incident Triage handle missing evidence?","relevant":["incident"],"answerable":True},
 {"question":"What is the population of Antarctica?","relevant":[],"answerable":False},
 {"question":"Who won the FIFA World Cup in 1998?","relevant":[],"answerable":False},
]
