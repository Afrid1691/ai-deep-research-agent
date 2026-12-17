# Evaluation results

LLM-as-a-judge scores (1-5) over 5 sample questions, demo mode (rule-based judge).

| Question | Relevance | Grounding | Coverage | Coherence | Overall | Sources | Verified claims |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| How do multi-agent systems coordinate work with LangGraph? | 5 | 5 | 4 | 5 | 4.75 | 5 | 15 |
| What is hybrid search and why combine BM25 with dense retrieval? | 5 | 5 | 4 | 5 | 4.75 | 4 | 12 |
| How does retrieval-augmented generation keep answers grounded? | 5 | 5 | 4 | 5 | 4.75 | 4 | 10 |
| How reliable is LLM-as-a-judge for evaluating AI agents? | 5 | 5 | 4 | 5 | 4.75 | 5 | 13 |
| Why use FastAPI to serve an agent pipeline? | 5 | 5 | 4 | 5 | 4.75 | 5 | 15 |
| **Average** | **5.00** | **5.00** | **4.00** | **5.00** | **4.75** | | |

## Judge rationales

- **How do multi-agent systems coordinate work with LangGraph?** — Demo judge: 20 valid citation(s) into 5 source(s) across 3 section(s); question-term overlap 100%.
- **What is hybrid search and why combine BM25 with dense retrieval?** — Demo judge: 16 valid citation(s) into 4 source(s) across 3 section(s); question-term overlap 100%.
- **How does retrieval-augmented generation keep answers grounded?** — Demo judge: 14 valid citation(s) into 4 source(s) across 3 section(s); question-term overlap 100%.
- **How reliable is LLM-as-a-judge for evaluating AI agents?** — Demo judge: 18 valid citation(s) into 5 source(s) across 3 section(s); question-term overlap 100%.
- **Why use FastAPI to serve an agent pipeline?** — Demo judge: 20 valid citation(s) into 5 source(s) across 3 section(s); question-term overlap 100%.
