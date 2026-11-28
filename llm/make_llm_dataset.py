"""
Builds the fine-tuning dataset for the AgentForStudent LLM (Arabic, chat format).

Each example = a student's real academic summary (from our dataset) -> the advice the agent should give.
The advice follows fixed rules, so the "correct" answer is known and we can measure if the model learned it:
  - weakest domain = lowest average score among Math / Programming / Systems / AI
  - status by CGPA
  - weekly study hours for the weak domain grow when the domain average is lower
The split is BY STUDENT (80% train / 20% test) so test students are never seen in training.
Output: llm_train.jsonl, llm_test.jsonl
"""
import json, random, sys
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "out/students_clean_features.xlsx"
random.seed(42)
AR = {"Math": "الرياضيات", "Programming": "البرمجة", "Systems": "الأنظمة", "AI": "الذكاء الاصطناعي"}
SYSTEM = "أنت AgentForStudent، مساعد أكاديمي لطلاب الذكاء الاصطناعي وعلوم الحاسب. ترد بالعربي باختصار ووضوح، وتعتمد على أرقام الطالب فقط."

g = pd.read_excel(SRC, sheet_name="grades_clean")
s = pd.read_excel(SRC, sheet_name="student_summary").set_index("student_id")

def status(cgpa):
    if cgpa >= 3.5: return "ممتاز"
    if cgpa >= 3.0: return "جيد جداً"
    if cgpa >= 2.5: return "جيد"
    if cgpa >= 2.0: return "مقبول ويحتاج متابعة"
    return "في خطر أكاديمي"

def hours_for(avg):
    return 6 if avg < 70 else 4 if avg < 78 else 3 if avg < 85 else 2

QUESTIONS = [
    "وش تنصحني أركز عليه الترم الجاي؟",
    "وين أضعف مجال عندي وكم ساعة أذاكره بالأسبوع؟",
    "حلل وضعي الأكاديمي وعطني خطة مختصرة.",
]

def example(sid, q):
    st = g[g.student_id == sid]
    dom = st[st.domain.isin(AR)].groupby("domain").score.mean().round(1)
    if len(dom) < 2:
        return None
    cgpa = float(s.loc[sid, "cgpa"]); fails = int((st.letter == "F").sum())
    last = st.sort_values("term_no").drop_duplicates("term_no", keep="last")
    trend = round(float(last.term_gpa.iloc[-1] - last.term_gpa.iloc[0]), 2) if len(last) > 1 else 0.0
    weak, strong = dom.idxmin(), dom.idxmax()
    facts = "، ".join(f"{AR[d]} {v}" for d, v in dom.items())
    user = (f"المستوى {int(s.loc[sid, 'level_no'])}، معدلي التراكمي {cgpa:.2f}، "
            f"متوسط درجاتي حسب المجال: {facts}، عدد المواد اللي رسبت فيها: {fails}، "
            f"تغيّر معدلي من أول ترم لآخر ترم: {trend:+.2f}. {q}")
    trend_txt = "معدلك يتحسن" if trend > 0.05 else "معدلك ينزل وهذا يحتاج انتباه" if trend < -0.05 else "معدلك ثابت تقريباً"
    answer = (f"وضعك العام: {status(cgpa)} (المعدل {cgpa:.2f})، و{trend_txt}.\n"
              f"أضعف مجال: {AR[weak]} (متوسط {dom[weak]}). خصص له {hours_for(dom[weak])} ساعات مذاكرة بالأسبوع.\n"
              f"أقوى مجال: {AR[strong]} (متوسط {dom[strong]}).\n"
              + (f"عندك {fails} مادة راسب فيها، فالأولوية إعادتها قبل المواد اللي تعتمد عليها.\n" if fails else "")
              + "راجع كل موضوع بعد يوم، ثم بعد 6 أيام، ثم بعد أسبوعين.")
    return {"student_id": int(sid), "weak_domain": weak,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": answer}]}

FAQ = [
    ("وش هو BKT؟", "BKT (Bayesian Knowledge Tracing) يحسب احتمال إن الطالب فاهم المجال، ويتحدث بعد كل درجة جديدة. يأخذ بالحسبان إن الطالب ممكن يخمّن صح أو يغلط وهو فاهم."),
    ("كيف تتوقع إني بتعثر؟", "أستخدم نموذج تعلم آلة تدرّب على درجات 300 طالب. يشوف معدلك السابق ودرجاتك في نفس المجال وفي المتطلبات، ويعطي احتمال إن درجتك تكون أقل من 75."),
    ("ليش تعطيني مراجعة بعد يوم ثم 6 أيام؟", "هذا التكرار المتباعد (SM-2). المراجعة على فترات تطول تثبّت المعلومة أكثر من المذاكرة مرة وحدة قبل الاختبار."),
    ("كيف ترتب جدول مذاكرتي؟", "أعطي كل مهمة أولوية حسب قرب موعدها ووزنها من الدرجة وضعفك في مادتها، وأوزع الساعات بدون ما أتعارض مع محاضراتك أو أتجاوز 5 ساعات باليوم."),
    ("من وين تجيب أجوبتك عن المواد؟", "من محاضرات ومراجع المقرر نفسه (RAG): أدور على أقرب مقطع لسؤالك وأجاوب منه، عشان ما أخترع معلومات."),
    ("وش الفرق بين Random Forest و Gradient Boosting؟", "Random Forest يبني أشجار كثيرة مستقلة ويأخذ متوسطها. Gradient Boosting يبني أشجار صغيرة وحدة بعد الثانية، وكل شجرة تصحح أخطاء اللي قبلها."),
]
FAQ_VARIANTS = ["", " اشرح باختصار.", " بكلام بسيط."]

ids = sorted(g.student_id.unique()); random.shuffle(ids)
cut = int(len(ids) * 0.8); train_ids, test_ids = set(ids[:cut]), set(ids[cut:])
train, test = [], []
for sid in ids:
    qs = QUESTIONS if sid in train_ids else [QUESTIONS[1]]
    for q in qs:
        ex = example(sid, q)
        if ex: (train if sid in train_ids else test).append(ex)
for q, a in FAQ:
    for v in FAQ_VARIANTS:
        train.append({"student_id": None, "weak_domain": None, "messages": [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": q + v}, {"role": "assistant", "content": a}]})
random.shuffle(train)
for name, rows in (("llm_train.jsonl", train), ("llm_test.jsonl", test)):
    with open(name, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"train={len(train)} test={len(test)} train_students={len(train_ids)} test_students={len(test_ids)}")
