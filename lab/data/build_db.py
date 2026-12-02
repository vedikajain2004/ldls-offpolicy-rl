"""Build the campus databases used by the text-to-SQL environment.

    python data/build_db.py            # writes campus_v0.db, campus_v1.db, campus_v2.db, schema.sql

All three databases share one schema but are filled from different random
seeds.  campus_v0.db is the database the questions are "about"; v1 and v2 are
the extra databases of the test suite: a query that is really correct returns
the gold result on every one of them, while a query that hard-codes the v0
answer does not.

The schema is invented for this course (not Spider or BIRD), so the model
cannot have memorised it during pretraining.
"""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = {0: 27, 1: 127, 2: 227}

SCHEMA = """\
CREATE TABLE departments (
    dept_id   INTEGER PRIMARY KEY,
    code      TEXT NOT NULL,        -- e.g. 'CSE'
    name      TEXT NOT NULL,        -- e.g. 'Computer Science and Engineering'
    building  TEXT NOT NULL
);
CREATE TABLE faculty (
    fac_id       INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    dept_id      INTEGER NOT NULL REFERENCES departments(dept_id),
    designation  TEXT NOT NULL,     -- 'Assistant Professor' | 'Associate Professor' | 'Professor'
    join_year    INTEGER NOT NULL
);
CREATE TABLE students (
    stu_id      INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    dept_id     INTEGER NOT NULL REFERENCES departments(dept_id),
    program     TEXT NOT NULL,      -- 'BTech' | 'MTech' | 'PhD'
    batch_year  INTEGER NOT NULL,   -- year of admission
    hostel      TEXT NOT NULL,      -- 'Aravali' | 'Nilgiri' | 'Shivalik' | 'Vindhya' | 'Day Scholar'
    home_state  TEXT NOT NULL,
    cgpa        REAL NOT NULL       -- 5.00 to 10.00, unique within a database
);
CREATE TABLE courses (
    course_id  INTEGER PRIMARY KEY,
    code       TEXT NOT NULL,       -- e.g. 'CSE542'
    title      TEXT NOT NULL,
    dept_id    INTEGER NOT NULL REFERENCES departments(dept_id),
    credits    INTEGER NOT NULL,    -- 2 or 4
    level      TEXT NOT NULL        -- 'UG' | 'PG'
);
CREATE TABLE offerings (
    offering_id  INTEGER PRIMARY KEY,
    course_id    INTEGER NOT NULL REFERENCES courses(course_id),
    fac_id       INTEGER NOT NULL REFERENCES faculty(fac_id),
    semester     TEXT NOT NULL,     -- 'Monsoon' | 'Winter'
    year         INTEGER NOT NULL
);
CREATE TABLE enrollments (
    stu_id       INTEGER NOT NULL REFERENCES students(stu_id),
    offering_id  INTEGER NOT NULL REFERENCES offerings(offering_id),
    grade        TEXT NOT NULL,     -- 'A+' 'A' 'A-' 'B' 'B-' 'C' 'C-' 'D' 'F'
    PRIMARY KEY (stu_id, offering_id)
);
"""

DEPARTMENTS = [
    ("CSE", "Computer Science and Engineering"),
    ("ECE", "Electronics and Communication Engineering"),
    ("MTH", "Mathematics"),
    ("CB", "Computational Biology"),
    ("HCD", "Human-Centred Design"),
    ("SSH", "Social Sciences and Humanities"),
]
DEPT_WEIGHTS = [0.32, 0.20, 0.13, 0.10, 0.13, 0.12]
BUILDINGS = ["A-Block", "B-Block", "R&D Block", "Old Academic Block"]

# (dept code, number, title); number >= 500 means a PG course.
CATALOG = [
    ("CSE", 101, "Introduction to Programming"), ("CSE", 102, "Data Structures and Algorithms"),
    ("CSE", 112, "Computer Organization"), ("CSE", 201, "Advanced Programming"),
    ("CSE", 202, "Fundamentals of Database Management Systems"), ("CSE", 222, "Algorithm Design and Analysis"),
    ("CSE", 231, "Operating Systems"), ("CSE", 232, "Computer Networks"),
    ("CSE", 343, "Machine Learning"), ("CSE", 344, "Computer Vision"),
    ("CSE", 345, "Foundations of Computer Security"), ("CSE", 350, "Compilers"),
    ("CSE", 506, "Data Mining"), ("CSE", 511, "Large Deep Learning Systems"),
    ("CSE", 525, "Theory of Computation"), ("CSE", 530, "Distributed Systems"),
    ("CSE", 556, "Natural Language Processing"), ("CSE", 564, "Reinforcement Learning"),
    ("ECE", 111, "Digital Circuits"), ("ECE", 113, "Basic Electronics"),
    ("ECE", 214, "Integrated Electronics"), ("ECE", 230, "Fields and Waves"),
    ("ECE", 250, "Signals and Systems"), ("ECE", 315, "Analog CMOS Circuit Design"),
    ("ECE", 340, "Digital Communication"), ("ECE", 351, "Probability and Random Processes"),
    ("ECE", 520, "VLSI Design Flow"), ("ECE", 540, "Wireless Networks"),
    ("ECE", 570, "Embedded Systems Design"), ("ECE", 575, "Radar Systems"),
    ("MTH", 100, "Linear Algebra"), ("MTH", 201, "Probability and Statistics"),
    ("MTH", 203, "Multivariate Calculus"), ("MTH", 210, "Discrete Structures"),
    ("MTH", 240, "Real Analysis"), ("MTH", 300, "Introduction to Mathematical Logic"),
    ("MTH", 372, "Statistical Inference"), ("MTH", 510, "Convex Optimization"),
    ("MTH", 515, "Graph Theory"), ("MTH", 542, "Stochastic Processes"),
    ("CB", 101, "Foundations of Biology"), ("CB", 201, "Cell Biology and Biochemistry"),
    ("CB", 302, "Algorithms in Bioinformatics"), ("CB", 310, "Molecular Biology"),
    ("CB", 520, "Systems Biology"), ("CB", 530, "Genomics Data Analysis"),
    ("CB", 560, "Protein Structure Prediction"),
    ("HCD", 101, "Design Thinking"), ("HCD", 201, "Visual Design and Communication"),
    ("HCD", 230, "Human-Computer Interaction"), ("HCD", 310, "Game Design"),
    ("HCD", 330, "Prototyping Interactive Systems"), ("HCD", 510, "Research Methods in HCI"),
    ("HCD", 540, "Accessibility and Inclusive Design"),
    ("SSH", 101, "Critical Thinking and Readings in Social Sciences"), ("SSH", 121, "Introduction to Sociology"),
    ("SSH", 201, "Introduction to Psychology"), ("SSH", 215, "Microeconomics"),
    ("SSH", 220, "Technology and Society"), ("SSH", 323, "Econometrics"),
    ("SSH", 330, "Indian Economy"), ("SSH", 505, "Ethics in Artificial Intelligence"),
]

FIRST_NAMES = [
    "Aarav", "Aditi", "Aditya", "Ananya", "Anika", "Arjun", "Aryan", "Avni", "Bhavya", "Chirag",
    "Deepika", "Dev", "Diya", "Gaurav", "Harsh", "Ishaan", "Ishita", "Kabir", "Kavya", "Krishna",
    "Lakshmi", "Manav", "Meera", "Mohit", "Naina", "Neha", "Nikhil", "Pooja", "Pranav", "Priya",
    "Rahul", "Riya", "Rohan", "Saanvi", "Sahil", "Sanya", "Shreya", "Siddharth", "Sneha", "Tanvi",
    "Tara", "Varun", "Vedant", "Vihaan", "Yash", "Zoya", "Farhan", "Gurpreet", "Joseph", "Lalit",
    "Mansi", "Nandini", "Omkar", "Parth", "Ritika", "Samar", "Tejas", "Uma", "Vikram", "Yamini",
]
SURNAMES = [
    "Agarwal", "Bansal", "Bhatt", "Chatterjee", "Chauhan", "Das", "Desai", "Dutta", "Gill", "Gupta",
    "Iyer", "Jain", "Joshi", "Kapoor", "Khan", "Kulkarni", "Kumar", "Malhotra", "Mehta", "Menon",
    "Mishra", "Nair", "Pandey", "Patel", "Pillai", "Rao", "Reddy", "Saxena", "Sen", "Shah",
    "Sharma", "Singh", "Sinha", "Srivastava", "Thomas", "Tiwari", "Varma", "Verma", "Yadav", "Zaidi",
]
STATES = [
    "Delhi", "Haryana", "Uttar Pradesh", "Rajasthan", "Bihar", "Punjab",
    "Maharashtra", "Karnataka", "Tamil Nadu", "West Bengal", "Kerala", "Madhya Pradesh",
]
STATE_WEIGHTS = [0.24, 0.12, 0.14, 0.07, 0.07, 0.06, 0.06, 0.05, 0.05, 0.05, 0.04, 0.05]
HOSTELS = ["Aravali", "Nilgiri", "Shivalik", "Vindhya", "Day Scholar"]
HOSTEL_WEIGHTS = [0.26, 0.22, 0.22, 0.16, 0.14]
DESIGNATIONS = ["Assistant Professor", "Associate Professor", "Professor"]
GRADES = ["A+", "A", "A-", "B", "B-", "C", "C-", "D", "F"]
GRADE_WEIGHTS = [0.06, 0.16, 0.20, 0.20, 0.14, 0.11, 0.07, 0.04, 0.02]
SLOTS = [(sem, yr) for yr in (2022, 2023, 2024, 2025) for sem in ("Monsoon", "Winter")]

N_STUDENTS = 420
N_FACULTY = 48
N_NON_TEACHING = 5      # faculty with no offerings at all (on leave, admin roles)


def unique_names(rng: random.Random, n: int, taken: set[str]) -> list[str]:
    out = []
    while len(out) < n:
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(SURNAMES)}"
        if name not in taken:
            taken.add(name)
            out.append(name)
    return out


def build(variant: int, path: Path) -> dict[str, int]:
    rng = random.Random(SEEDS[variant])
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)

    # departments: same names everywhere, buildings differ by variant
    dept_ids = {}
    for i, (code, name) in enumerate(DEPARTMENTS, start=1):
        dept_ids[code] = i
        conn.execute("INSERT INTO departments VALUES (?,?,?,?)", (i, code, name, rng.choice(BUILDINGS)))
    dept_codes = [c for c, _ in DEPARTMENTS]

    taken: set[str] = set()

    # faculty: every department gets at least three
    fac_depts = dept_codes * 3 + rng.choices(dept_codes, DEPT_WEIGHTS, k=N_FACULTY - 3 * len(dept_codes))
    faculty = []
    for fac_id, (code, name) in enumerate(zip(fac_depts, unique_names(rng, N_FACULTY, taken)), start=1):
        desig = rng.choices(DESIGNATIONS, [0.45, 0.30, 0.25])[0]
        lo = {"Assistant Professor": 2016, "Associate Professor": 2010, "Professor": 2004}[desig]
        join_year = rng.randint(lo, min(lo + 12, 2025))
        faculty.append((fac_id, name, dept_ids[code], desig, join_year))
    conn.executemany("INSERT INTO faculty VALUES (?,?,?,?,?)", faculty)
    non_teaching = set(rng.sample([f[0] for f in faculty], N_NON_TEACHING))

    # students: CGPA values are unique so "top-k by CGPA" has no ties
    cgpas = [c / 100 for c in rng.sample(range(500, 1001), N_STUDENTS)]
    students = []
    for stu_id, name in enumerate(unique_names(rng, N_STUDENTS, taken), start=1):
        code = rng.choices(dept_codes, DEPT_WEIGHTS)[0]
        program = rng.choices(["BTech", "MTech", "PhD"], [0.68, 0.18, 0.14])[0]
        batch = {"BTech": rng.randint(2021, 2025), "MTech": rng.randint(2023, 2025),
                 "PhD": rng.randint(2019, 2025)}[program]
        hostel = rng.choices(HOSTELS, HOSTEL_WEIGHTS)[0]
        state = rng.choices(STATES, STATE_WEIGHTS)[0]
        students.append((stu_id, name, dept_ids[code], program, batch, hostel, state, cgpas[stu_id - 1]))
    conn.executemany("INSERT INTO students VALUES (?,?,?,?,?,?,?,?)", students)

    # courses: each variant keeps ~85% of the catalogue with its own credit assignment
    courses = []
    for code, num, title in CATALOG:
        if rng.random() < 0.85:
            level = "PG" if num >= 500 else "UG"
            credits = rng.choices([2, 4], [0.3, 0.7])[0]
            courses.append((len(courses) + 1, f"{code}{num}", title, dept_ids[code], credits, level))
    conn.executemany("INSERT INTO courses VALUES (?,?,?,?,?,?)", courses)

    # offerings: taught by a teaching faculty member of the course's department
    teachers = {d: [f[0] for f in faculty if f[2] == d and f[0] not in non_teaching] for d in dept_ids.values()}
    offerings = []
    for course_id, _, _, dept_id, _, _ in courses:
        pool = teachers[dept_id] or [f[0] for f in faculty if f[0] not in non_teaching]
        for sem, yr in SLOTS:
            if rng.random() < 0.40:
                offerings.append((len(offerings) + 1, course_id, rng.choice(pool), sem, yr))
    conn.executemany("INSERT INTO offerings VALUES (?,?,?,?,?)", offerings)

    # enrollments: UG courses draw BTech students, PG courses draw MTech/PhD (+ some senior BTech)
    by_id = {s[0]: s for s in students}
    course_by_id = {c[0]: c for c in courses}
    enrollments = []
    for off_id, course_id, _, _, yr in offerings:
        level, dept_id = course_by_id[course_id][5], course_by_id[course_id][3]
        if level == "UG":
            pool = [s for s in students if s[3] == "BTech" and yr - 4 < s[4] <= yr]
        else:
            pool = [s for s in students if (s[3] in ("MTech", "PhD") and s[4] <= yr)
                    or (s[3] == "BTech" and s[4] <= yr - 2)]
        if not pool:
            continue
        # students of the course's own department are three times as likely to enrol
        weights = [3.0 if s[2] == dept_id else 1.0 for s in pool]
        k = min(len(pool), rng.randint(6, 30))
        chosen: set[int] = set()
        while len(chosen) < k:
            chosen.add(rng.choices(pool, weights)[0][0])
        for stu_id in sorted(chosen):
            enrollments.append((stu_id, off_id, rng.choices(GRADES, GRADE_WEIGHTS)[0]))
    conn.executemany("INSERT INTO enrollments VALUES (?,?,?)", enrollments)
    conn.commit()
    conn.close()
    assert all(s[0] in by_id for s in students)
    return {"departments": len(DEPARTMENTS), "faculty": len(faculty), "students": len(students),
            "courses": len(courses), "offerings": len(offerings), "enrollments": len(enrollments)}


def main() -> None:
    (HERE / "schema.sql").write_text(SCHEMA, encoding="utf-8")
    for v in SEEDS:
        stats = build(v, HERE / f"campus_v{v}.db")
        print(f"campus_v{v}.db  " + "  ".join(f"{k}={n}" for k, n in stats.items()))
    print("schema.sql written")


if __name__ == "__main__":
    main()
