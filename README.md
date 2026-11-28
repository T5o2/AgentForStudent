# AgentForStudent

مشروع مادة AI3101: وكيل ذكي يساعد الطالب الجامعي في دراسته. يتتبّع مستوى فهم الطالب لكل مجال (BKT)، ويتوقع المواد اللي ممكن يتعثر فيها (Random Forest و Gradient Boosting)، ويسوي له جدول مذاكرة ومواعيد مراجعة (CSP + SM-2)، ويجاوب أسئلته من مادة المقرر (RAG).

## الملفات
| الملف | وش هو |
| --- | --- |
| `students_by_term_150.xlsx` | الداتا: 300 طالب (محاكاة)، و7,912 درجة، و43 مادة |
| `AgentForStudent.ipynb` | الكود بصيغة دفتر Colab |
| `agent_for_student.py` | نفس الكود كملف بايثون واحد (لـ VS Code) |
| `llm/LLM_FineTuning.ipynb` | تدريب النموذج اللغوي (LoRA) على بيانات المشروع |
| `llm/llm_train.jsonl` و `llm/llm_test.jsonl` | بيانات تدريب واختبار النموذج اللغوي |
| `llm/make_llm_dataset.py` | الكود اللي يولّد بيانات التدريب من الداتا |

## طريقة التشغيل
**في Google Colab:** افتح [الكود في Colab](https://colab.research.google.com/github/T5o2/AgentForStudent/blob/main/AgentForStudent.ipynb)، واضغط **Runtime ← Run all**. الكود يحمّل الداتا بنفسه.

**في VS Code:** حط ملف الإكسل جنب ملف الكود، وشغّل الأوامر هذي:
```
pip install pandas scikit-learn matplotlib openpyxl
python agent_for_student.py students_by_term_150.xlsx out
```

## تدريب النموذج اللغوي
افتح [دفتر التدريب في Colab](https://colab.research.google.com/github/T5o2/AgentForStudent/blob/main/llm/LLM_FineTuning.ipynb)، واضغط **Runtime ← Run all** (يحتاج GPU، والملف يطلبه تلقائياً).

**النتيجة (على 60 طالب ما دخلوا التدريب):** نموذج Qwen2.5-1.5B بعد التدريب حدد أضعف مجال صح بنسبة **93%** بعد ما كانت 15% قبل التدريب، والتزم بشكل الرد 100%.

![منحنى التدريب](llm/loss_curve.png)

## الفريق
- تركي محمد تركي الدوسري
- عيد وليد عيد الجهني
- عبدالمجيد محمد بخروش الزهراني
