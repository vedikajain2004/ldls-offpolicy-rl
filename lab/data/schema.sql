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
