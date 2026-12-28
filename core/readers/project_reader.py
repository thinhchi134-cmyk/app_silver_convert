"""Microsoft Project search summaries, without opening external subprojects."""
from collections import Counter, deque

from .structured_summary import Summary, MAX_CHARS


def _get(item, name):
    getter = getattr(item, "get" + name, None)
    if getter is not None:
        return getter()
    return None


def _fields(item, names):
    parts = []
    for name in names.split():
        value = _get(item, name)
        if value is not None and str(value).strip():
            parts.append(f"{name}: {str(value).strip()}")
    return " | ".join(parts)


def _ref(item):
    if item is None:
        return ""
    return _fields(item, "UniqueID Name")


def _custom(item, fields):
    parts = []
    for alias, field in fields:
        value = item.getCachedValue(field)
        if value is not None:
            parts.append(f"{alias}: {value}")
    return "".join(" | " + part for part in parts)


class _Section:
    """Keep short sections intact, then prefer first and last records."""
    def __init__(self, title, budget):
        self.title = title
        self.limit = budget * MAX_CHARS
        self.size = self.count = 0
        self.first = []
        self.last = deque(maxlen=2)

    def append(self, line):
        if not line:
            return
        self.count += 1
        self.size += len(line) + 1
        if self.size <= self.limit or not self.first:
            self.first.append(line)
        else:
            self.last.append(line)

    def emit(self, out):
        if self.count:
            lines = self.first + list(self.last)
            skipped = self.count - len(lines)
            header = f"{self.title}: {self.count}"
            if skipped:
                header += f" (lược {skipped})"
                out.omitted += skipped
            out.add(self.title, [header, *lines])


def summarize(project, name):
    out = Summary()
    props = project.getProjectProperties()
    properties = _fields(props, "ProjectTitle Name Subject Company Manager Author StartDate FinishDate "
                        "StatusDate CurrencySymbol PercentageComplete Cost Work Comments Notes")
    aliases = {"TASK": [], "RESOURCE": [], "ASSIGNMENT": []}
    for field in project.getCustomFields():
        alias = _get(field, "Alias")
        kind = _get(field, "FieldType")
        if alias and kind is not None:
            aliases.setdefault(str(kind.getFieldTypeClass()), []).append((str(alias), kind))

    milestones = _Section("Mốc", 3)
    phases = _Section("Công việc tổng hợp", 3)
    critical = _Section("Đường găng", 3)
    tasks = _Section("Công việc", 4)
    resources = _Section("Nguồn lực", 2)
    assignments = _Section("Phân công", 2)
    links = _Section("Quan hệ công việc", 2)
    calendars = _Section("Lịch", 1)
    counts = Counter()
    for task in project.getTasks():
        if task is None:
            continue
        counts["tasks"] += 1
        line = _fields(task, "ID UniqueID WBS Name Start Finish Duration PercentageComplete "
                       "ActualStart ActualFinish BaselineStart BaselineFinish RemainingDuration "
                       "Work Cost ActualCost BaselineCost ConstraintType ConstraintDate Deadline Priority")
        line += _custom(task, aliases["TASK"])
        notes = _get(task, "Notes")
        if notes:
            line += f" | Ghi chú: {notes}"
        if task.getCritical():
            line += " | Critical"
            counts["critical"] += 1
        if task.getMilestone():
            milestones.append(line)
        elif task.getSummary():
            phases.append(line)
        elif task.getCritical():
            critical.append(line)
        else:
            tasks.append(line)

    for resource in project.getResources():
        if resource is not None:
            resources.append(_fields(resource, "UniqueID Name Type Group EmailAddress MaxUnits "
                                      "StandardRate OvertimeRate Work Cost Notes")
                             + _custom(resource, aliases["RESOURCE"]))
    for assignment in project.getResourceAssignments():
        task = _ref(assignment.getTask())
        resource = _ref(assignment.getResource())
        info = _fields(assignment, "Start Finish Units Work ActualWork Cost Notes")
        assignments.append(f"{task} → {resource} | {info}" + _custom(assignment, aliases["ASSIGNMENT"]))
    for relation in project.getRelations():
        before = _ref(relation.getPredecessorTask())
        after = _ref(relation.getSuccessorTask())
        links.append(f"{before} → {after} | " + _fields(relation, "Type Lag Notes"))
    for calendar in project.getCalendars():
        calendars.append(_fields(calendar, "UniqueID Name Type"))
        for exception in calendar.getCalendarExceptions():
            calendars.append(f"{calendar.getName()} | " + _fields(exception, "Name FromDate ToDate"))

    detail = (f"MPP · {name}. {counts['tasks']} công việc, {milestones.count} mốc, "
              f"{counts['critical']} công việc đường găng, {resources.count} nguồn lực, "
              f"{assignments.count} phân công, {links.count} quan hệ.")
    if properties or any(aliases.values()):
        out.add("Dự án", [properties, *[f"{family} · {a}: {k}" for family, fields in aliases.items()
                                        for a, k in fields]])
    for section in (milestones, phases, critical, tasks, resources, assignments, links, calendars):
        section.emit(out)
    return out.result(detail)


def read(path, ext, ocr):
    try:
        import jpype
        import mpxj  # Registers MPXJ jars with JPype.
        if not jpype.isJVMStarted():
            jpype.startJVM()
        from org.mpxj.mpp import MPPReader
    except (ImportError, OSError, RuntimeError) as error:
        return [], None, f"Cần MPXJ và Java để đọc MPP: {error}", "UNSUPPORTED", False
    reader = MPPReader()
    reader.setRespectPasswordProtection(True)
    return summarize(reader.read(str(path)), path.name)
