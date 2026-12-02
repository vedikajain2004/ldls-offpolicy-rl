"""Generate the text-to-SQL task set procedurally.

    python data/make_tasks.py          # writes data/tasks.jsonl

Each template = paraphrased question patterns + a gold SQL pattern + a parameter
sampler.  Templates are grouped into four difficulty tiers:

    tier 1  single-table filter          tier 3  joins
    tier 2  single-table aggregation     tier 4  GROUP BY / HAVING / nesting / ordering

Every candidate task must pass the data-quality filters below before it is kept:

    1. the gold query runs on all three databases;
    2. its result is non-empty on all three (an empty gold result is matched by
       any query that returns nothing, e.g. WHERE 0);
    3. its result has at most MAX_ROWS rows on campus_v0;
    4. its result is NOT identical on all three databases (otherwise a constant
       answer passes the test suite);
    5. for "which X has the most ..." templates, the top answer is not tied;
    6. its question text is not a duplicate.

The train / held-out split is by TEMPLATE, not by task: two tasks from the same
template differ only in their parameters, so a task-level split would leak.
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DBS = [HERE / f"campus_v{i}.db" for i in range(3)]
OUT = HERE / "tasks.jsonl"
TASKS_PER_TEMPLATE = 10
MAX_ROWS = 40
HELD_OUT = {"T05", "T10", "T17", "T23"}      # one template per tier

PROGRAMS = ["BTech", "MTech", "PhD"]
BATCH = {"BTech": range(2021, 2026), "MTech": range(2023, 2026), "PhD": range(2019, 2026)}
HOSTELS = ["Aravali", "Nilgiri", "Shivalik", "Vindhya"]
DESIGNATIONS = ["Assistant Professor", "Associate Professor", "Professor"]
SEMESTERS = ["Monsoon", "Winter"]
YEARS = [2022, 2023, 2024, 2025]
GRADES = ["A+", "A", "B", "C"]
PREFIXES = ["CSE", "ECE", "MTH", "CB", "HCD", "SSH"]


def load_context() -> dict:
    conns = [sqlite3.connect(p) for p in DBS]
    c0 = conns[0]
    codes = [set(r[0] for r in c.execute("SELECT code FROM courses")) for c in conns]
    common = sorted(set.intersection(*codes))
    titles = dict(c0.execute("SELECT code, title FROM courses"))
    return {
        "depts": [r[0] for r in c0.execute("SELECT name FROM departments ORDER BY dept_id")],
        "states": [r[0] for r in c0.execute("SELECT DISTINCT home_state FROM students ORDER BY 1")],
        "courses": [(code, titles[code]) for code in common],
    }


def pick_program_year(rng):
    p = rng.choice(PROGRAMS)
    return p, rng.choice(list(BATCH[p]))


# ---------------------------------------------------------------------------
# Templates. `q` holds paraphrases; `sql` is the gold query; `params` samples a dict.
# ---------------------------------------------------------------------------
def _t01(rng, ctx):
    p, y = pick_program_year(rng)
    return {"P": p, "Y": y}


def _t02(rng, ctx):
    return {"D": rng.choice(DESIGNATIONS), "Y": rng.choice(range(2008, 2023))}


def _t04(rng, ctx):
    return {"S": rng.choice(ctx["states"]), "G": rng.choice(["8.0", "8.5", "9.0"])}


def _t05(rng, ctx):
    return {"H": rng.choice(HOSTELS), "G": rng.choice(["5.5", "6.0", "6.5"]), "P": rng.choice(PROGRAMS)}


def _course(rng, ctx):
    code, title = rng.choice(ctx["courses"])
    return code, title


TEMPLATES = [
    # ------------------------------- tier 1: filter -------------------------------
    dict(id="T01", tier=1, params=_t01,
         q=["List the names of all {P} students admitted in {Y}.",
            "Which {P} students joined in the {Y} batch? Give their names.",
            "Show the names of students in the {P} program whose batch year is {Y}."],
         sql="SELECT name FROM students WHERE program = '{P}' AND batch_year = {Y}"),
    dict(id="T02", tier=1, params=_t02,
         q=["Give the names of every {D} who joined after {Y}.",
            "Which faculty members with the designation {D} have a join year later than {Y}?"],
         sql="SELECT name FROM faculty WHERE designation = '{D}' AND join_year > {Y}"),
    dict(id="T03", tier=1, params=lambda rng, ctx: {"C": rng.choice([2, 4]), "L": rng.choice(["UG", "PG"]), "pre": rng.choice(PREFIXES)},
         q=["What are the titles of the {L} courses worth {C} credits whose code starts with {pre}?",
            "List the titles of all {C}-credit {L} courses with a course code beginning with '{pre}'."],
         sql="SELECT title FROM courses WHERE credits = {C} AND level = '{L}' AND code LIKE '{pre}%'"),
    dict(id="T04", tier=1, params=_t04,
         q=["Which students from {S} have a CGPA above {G}? Give their names.",
            "List the names of students whose home state is {S} and whose CGPA is greater than {G}."],
         sql="SELECT name FROM students WHERE home_state = '{S}' AND cgpa > {G}"),
    dict(id="T05", tier=1, params=_t05,
         q=["Which {P} students living in {H} have a CGPA below {G}? Give their names.",
            "List the names of {P} students in the {H} hostel whose CGPA is less than {G}."],
         sql="SELECT name FROM students WHERE program = '{P}' AND hostel = '{H}' AND cgpa < {G}"),
    # ----------------------------- tier 2: aggregation ----------------------------
    dict(id="T06", tier=2, params=lambda rng, ctx: {"P": rng.choice(PROGRAMS), "S": rng.choice(ctx["states"])},
         q=["How many {P} students are from {S}?",
            "Count the {P} students whose home state is {S}."],
         sql="SELECT COUNT(*) FROM students WHERE program = '{P}' AND home_state = '{S}'"),
    dict(id="T07", tier=2, params=_t01,
         q=["What is the average CGPA of {P} students admitted in {Y}?",
            "Compute the mean CGPA of the {Y} batch of {P} students."],
         sql="SELECT AVG(cgpa) FROM students WHERE program = '{P}' AND batch_year = {Y}"),
    dict(id="T08", tier=2, params=lambda rng, ctx: {"H": rng.choice(HOSTELS), "P": rng.choice(PROGRAMS)},
         q=["What is the highest CGPA among {P} students living in {H}?",
            "Find the maximum CGPA of any {P} student in the {H} hostel."],
         sql="SELECT MAX(cgpa) FROM students WHERE hostel = '{H}' AND program = '{P}'"),
    dict(id="T09", tier=2, params=_t01,
         q=["How many different home states do the {P} students admitted in {Y} come from?",
            "Count the distinct home states among {P} students of the {Y} batch."],
         sql="SELECT COUNT(DISTINCT home_state) FROM students WHERE program = '{P}' AND batch_year = {Y}"),
    dict(id="T10", tier=2, params=lambda rng, ctx: {"D": rng.choice(DESIGNATIONS), "Y": rng.choice(range(2008, 2020))},
         q=["Among faculty with the designation {D} who joined after {Y}, what is the earliest join year?",
            "What is the smallest join year of any {D} whose join year is later than {Y}?"],
         sql="SELECT MIN(join_year) FROM faculty WHERE designation = '{D}' AND join_year > {Y}"),
    dict(id="T11", tier=2, params=lambda rng, ctx: {"L": rng.choice(["UG", "PG"]), "C": rng.choice([2, 4]), "pre": rng.choice(PREFIXES)},
         q=["How many {L} courses with a code starting with {pre} carry {C} credits?",
            "Count the {C}-credit courses at the {L} level whose course code begins with '{pre}'."],
         sql="SELECT COUNT(*) FROM courses WHERE level = '{L}' AND credits = {C} AND code LIKE '{pre}%'"),
    # -------------------------------- tier 3: joins --------------------------------
    dict(id="T12", tier=3, params=lambda rng, ctx: {"P": rng.choice(PROGRAMS), "Dept": rng.choice(ctx["depts"])},
         q=["List the names of {P} students in the {Dept} department.",
            "Which students of the {Dept} department are in the {P} program? Give their names."],
         sql="SELECT s.name FROM students s JOIN departments d ON s.dept_id = d.dept_id "
             "WHERE d.name = '{Dept}' AND s.program = '{P}'"),
    dict(id="T13", tier=3, params=lambda rng, ctx: {"D": rng.choice(DESIGNATIONS), "Dept": rng.choice(ctx["depts"])},
         q=["Which faculty members of the {Dept} department hold the designation {D}?",
            "Give the names of the {D}s in the {Dept} department."],
         sql="SELECT f.name FROM faculty f JOIN departments d ON f.dept_id = d.dept_id "
             "WHERE d.name = '{Dept}' AND f.designation = '{D}'"),
    dict(id="T14", tier=3, params=lambda rng, ctx: {"Dept": rng.choice(ctx["depts"]), "Sem": rng.choice(SEMESTERS), "Y": rng.choice(YEARS)},
         q=["Which {Dept} courses were offered in the {Sem} {Y} semester? Give their titles.",
            "List the titles of courses from the {Dept} department that ran in {Sem} {Y}."],
         sql="SELECT c.title FROM offerings o JOIN courses c ON o.course_id = c.course_id "
             "JOIN departments d ON c.dept_id = d.dept_id "
             "WHERE d.name = '{Dept}' AND o.semester = '{Sem}' AND o.year = {Y}"),
    dict(id="T15", tier=3, params=lambda rng, ctx: dict(zip(("code", "title"), _course(rng, ctx))),
         q=["Who has taught {code} ({title})? List each faculty member's name once.",
            "Give the distinct names of faculty who have taught the course {code}, {title}."],
         sql="SELECT DISTINCT f.name FROM faculty f JOIN offerings o ON f.fac_id = o.fac_id "
             "JOIN courses c ON o.course_id = c.course_id WHERE c.code = '{code}'"),
    dict(id="T16", tier=3, params=lambda rng, ctx: {**dict(zip(("code", "title"), _course(rng, ctx))), "G": rng.choice(GRADES)},
         q=["How many times was a grade of {G} awarded in {code} ({title}), across all its offerings?",
            "Count the enrollments in {code} that received the grade {G}, over every offering of the course."],
         sql="SELECT COUNT(*) FROM enrollments e JOIN offerings o ON e.offering_id = o.offering_id "
             "JOIN courses c ON o.course_id = c.course_id WHERE c.code = '{code}' AND e.grade = '{G}'"),
    dict(id="T17", tier=3, params=lambda rng, ctx: {"H": rng.choice(HOSTELS), "Dept": rng.choice(ctx["depts"])},
         q=["Which students living in {H} received an A+ in at least one {Dept} course? List each name once.",
            "Give the distinct names of {H} residents who earned an A+ in some course offered by the {Dept} department."],
         sql="SELECT DISTINCT s.name FROM students s JOIN enrollments e ON s.stu_id = e.stu_id "
             "JOIN offerings o ON e.offering_id = o.offering_id JOIN courses c ON o.course_id = c.course_id "
             "JOIN departments d ON c.dept_id = d.dept_id WHERE s.hostel = '{H}' AND e.grade = 'A+' AND d.name = '{Dept}'"),
    dict(id="T18", tier=3, params=lambda rng, ctx: {"Dept": rng.choice(ctx["depts"]), "Y": rng.choice(YEARS)},
         q=["How many course offerings did the {Dept} department run in {Y}?",
            "Count the offerings of {Dept} courses in the year {Y}, over both semesters."],
         sql="SELECT COUNT(*) FROM offerings o JOIN courses c ON o.course_id = c.course_id "
             "JOIN departments d ON c.dept_id = d.dept_id WHERE d.name = '{Dept}' AND o.year = {Y}"),
    # ------------------------- tier 4: group / having / nested -------------------------
    dict(id="T19", tier=4, params=lambda rng, ctx: {"Dept": rng.choice(ctx["depts"])},
         q=["For each program, how many students does the {Dept} department have? Return the program and the count.",
            "Break down the {Dept} department's students by program: give each program with its number of students."],
         sql="SELECT s.program, COUNT(*) FROM students s JOIN departments d ON s.dept_id = d.dept_id "
             "WHERE d.name = '{Dept}' GROUP BY s.program"),
    dict(id="T20", tier=4, params=lambda rng, ctx: {"N": rng.choice(range(5, 11))},
         q=["Which departments have more than {N} faculty members? Give the department names.",
            "List the names of departments with over {N} faculty."],
         sql="SELECT d.name FROM departments d JOIN faculty f ON d.dept_id = f.dept_id "
             "GROUP BY d.dept_id HAVING COUNT(*) > {N}"),
    dict(id="T21", tier=4, ordered=True,
         params=lambda rng, ctx: {**dict(zip(("P", "Y"), pick_program_year(rng))), "K": rng.choice([3, 5])},
         q=["Who are the top {K} {P} students by CGPA in the {Y} batch? List their names from highest CGPA to lowest.",
            "Give the names of the {K} highest-CGPA {P} students admitted in {Y}, ordered by CGPA in descending order."],
         sql="SELECT name FROM students WHERE program = '{P}' AND batch_year = {Y} ORDER BY cgpa DESC LIMIT {K}"),
    dict(id="T22", tier=4, params=lambda rng, ctx: {"Dept": rng.choice(ctx["depts"]), "Y": rng.choice(range(2021, 2026))},
         q=["Which {Dept} students admitted in {Y} have a CGPA above the average CGPA of all students admitted in {Y}?",
            "List the names of students in the {Dept} department from the {Y} batch whose CGPA exceeds the {Y} batch average (all departments)."],
         sql="SELECT s.name FROM students s JOIN departments d ON s.dept_id = d.dept_id "
             "WHERE d.name = '{Dept}' AND s.batch_year = {Y} "
             "AND s.cgpa > (SELECT AVG(cgpa) FROM students WHERE batch_year = {Y})"),
    dict(id="T23", tier=4, params=lambda rng, ctx: {"N": rng.choice([12, 15, 20]), "Sem": rng.choice(SEMESTERS), "Y": rng.choice(YEARS)},
         q=["Which course titles had more than {N} students enrolled in a single offering in the {Sem} {Y} semester?",
            "List the titles of courses whose {Sem} {Y} offering enrolled over {N} students."],
         sql="SELECT c.title FROM offerings o JOIN courses c ON o.course_id = c.course_id "
             "JOIN enrollments e ON e.offering_id = o.offering_id "
             "WHERE o.semester = '{Sem}' AND o.year = {Y} GROUP BY o.offering_id HAVING COUNT(*) > {N}"),
    dict(id="T24", tier=4, params=lambda rng, ctx: {"P": rng.choice(PROGRAMS), "Dept": rng.choice(ctx["depts"])},
         q=["Among the four hostels (ignore day scholars), which one houses the most {P} students of the {Dept} department?",
            "Excluding day scholars, which hostel has the largest number of {Dept} {P} students?"],
         sql="SELECT s.hostel FROM students s JOIN departments d ON s.dept_id = d.dept_id "
             "WHERE d.name = '{Dept}' AND s.program = '{P}' AND s.hostel <> 'Day Scholar' "
             "GROUP BY s.hostel ORDER BY COUNT(*) DESC LIMIT 1",
         tie_sql="SELECT COUNT(*) FROM students s JOIN departments d ON s.dept_id = d.dept_id "
                 "WHERE d.name = '{Dept}' AND s.program = '{P}' AND s.hostel <> 'Day Scholar' "
                 "GROUP BY s.hostel ORDER BY 1 DESC LIMIT 2"),
    dict(id="T25", tier=4, params=lambda rng, ctx: {"Dept": rng.choice(ctx["depts"])},
         q=["Which faculty members of the {Dept} department have never taught any course offering?",
            "List the {Dept} faculty who do not appear as the instructor of any offering."],
         sql="SELECT f.name FROM faculty f JOIN departments d ON f.dept_id = d.dept_id "
             "WHERE d.name = '{Dept}' AND f.fac_id NOT IN (SELECT fac_id FROM offerings)"),
    dict(id="T26", tier=4, params=lambda rng, ctx: {"Dept": rng.choice(ctx["depts"]), "Y": rng.choice(YEARS)},
         q=["For each semester of {Y}, how many enrollments were there in {Dept} courses? Return the semester and the count.",
            "Give the number of enrollments in {Dept} courses in {Y}, split by semester (semester, count)."],
         sql="SELECT o.semester, COUNT(*) FROM enrollments e JOIN offerings o ON e.offering_id = o.offering_id "
             "JOIN courses c ON o.course_id = c.course_id JOIN departments d ON c.dept_id = d.dept_id "
             "WHERE d.name = '{Dept}' AND o.year = {Y} GROUP BY o.semester"),
    dict(id="T27", tier=4,
         params=lambda rng, ctx: dict(zip(("codeA", "titleA", "codeB", "titleB"),
                                          [x for pair in rng.sample(ctx["courses"], 2) for x in pair])),
         q=["Which students have taken both {codeA} ({titleA}) and {codeB} ({titleB})? Give their names.",
            "List the names of students who enrolled in {codeA} and also in {codeB}."],
         sql="SELECT s.name FROM students s WHERE s.stu_id IN (SELECT e.stu_id FROM enrollments e "
             "JOIN offerings o ON e.offering_id = o.offering_id JOIN courses c ON o.course_id = c.course_id "
             "WHERE c.code = '{codeA}') AND s.stu_id IN (SELECT e.stu_id FROM enrollments e "
             "JOIN offerings o ON e.offering_id = o.offering_id JOIN courses c ON o.course_id = c.course_id "
             "WHERE c.code = '{codeB}')"),
]


def normalise(rows) -> Counter:
    return Counter(tuple(round(v, 4) if isinstance(v, float) else v for v in r) for r in rows)


def try_task(tpl: dict, params: dict, conns) -> tuple:
    """Return (ok, reason) after applying the data-quality filters."""
    sql = tpl["sql"].format(**params)
    try:
        results = [c.execute(sql).fetchall() for c in conns]
    except sqlite3.Error as e:
        return False, f"gold fails: {e}"
    if any(len(r) == 0 for r in results):
        return False, "empty on some database"
    if len(results[0]) > MAX_ROWS:
        return False, "too many rows"
    if all(normalise(r) == normalise(results[0]) for r in results[1:]):
        return False, "same result on every database"
    if "tie_sql" in tpl:
        for c in conns:
            top = [r[0] for r in c.execute(tpl["tie_sql"].format(**params))]
            if len(top) > 1 and top[0] == top[1]:
                return False, "tie for the top answer"
    return True, "ok"


def main() -> None:
    rng = random.Random(2026)
    ctx = load_context()
    conns = [sqlite3.connect(p) for p in DBS]
    tasks, seen_q, rejects = [], set(), Counter()
    for tpl in TEMPLATES:
        kept, seen_params = 0, set()
        for _ in range(300):
            if kept == TASKS_PER_TEMPLATE:
                break
            params = tpl["params"](rng, ctx)
            key = tuple(sorted(params.items()))
            if key in seen_params:
                continue
            seen_params.add(key)
            ok, reason = try_task(tpl, params, conns)
            if not ok:
                rejects[reason] += 1
                continue
            question = rng.choice(tpl["q"]).format(**params)
            if question in seen_q:
                rejects["duplicate question"] += 1
                continue
            seen_q.add(question)
            kept += 1
            tasks.append({
                "task_id": f"{tpl['id']}-{kept:02d}",
                "question": question,
                "gold_sql": tpl["sql"].format(**params),
                "ordered": bool(tpl.get("ordered", False)),
                "tier": tpl["tier"],
                "template_id": tpl["id"],
                "split": "heldout" if tpl["id"] in HELD_OUT else "train",
            })
        if kept < 3:
            print(f"warning: template {tpl['id']} produced only {kept} tasks", file=sys.stderr)

    with OUT.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    by_split = Counter(t["split"] for t in tasks)
    by_tier = Counter(t["tier"] for t in tasks)
    print(f"{len(tasks)} tasks -> {OUT.name}  (train {by_split['train']}, heldout {by_split['heldout']})")
    print("per tier: " + ", ".join(f"tier {k}: {by_tier[k]}" for k in sorted(by_tier)))
    print("rejected candidates: " + ", ".join(f"{r}: {n}" for r, n in rejects.most_common()))


if __name__ == "__main__":
    main()
