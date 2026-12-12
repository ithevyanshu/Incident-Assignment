"""Generate a synthetic IT incident dataset. No real people or company data."""
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

ROWS = 200_000
SEED = 42
OUT = Path(__file__).parent / "data" / "incidents.csv"

# group: (share, category, [(subcategory, configuration item, [short descriptions])])
GROUPS = {
    "Service Desk": (16, "Inquiry", [
        ("General", "Service Portal", ["How do I request new software", "Need status of my earlier request", "Question about IT policy", "Service portal page not loading"]),
        ("Peripherals", "Desk Phone", ["Desk phone has no dial tone", "Need help setting voicemail", "Meeting room booking help needed"])]),
    "End User Computing": (17, "Hardware", [
        ("Laptop", "Corporate Laptop", ["Laptop not turning on", "Laptop running very slow", "Blue screen after update", "Laptop battery drains quickly", "Docking station not detecting monitor"]),
        ("Printer", "Office Printer", ["Printer not printing", "Paper jam error on printer", "Cannot add network printer"])]),
    "Network Support": (13, "Network", [
        ("VPN", "VPN Gateway", ["VPN connection not working", "VPN disconnects frequently", "Unable to connect to corporate VPN"]),
        ("WiFi", "Wireless Controller", ["Office wifi not connecting", "Slow internet on floor", "Cannot reach internal sites from office"])]),
    "Identity and Access": (12, "Access", [
        ("Password", "Active Directory", ["Password reset required", "Account locked out", "Unable to log in with domain password"]),
        ("MFA", "SSO Platform", ["MFA code not received", "Single sign on failing", "Need access to shared folder"])]),
    "Email and Collaboration": (11, "Software", [
        ("Email", "Mail Server", ["Outlook not receiving emails", "Cannot send email with attachment", "Mailbox is full", "Shared mailbox missing in Outlook"]),
        ("Meetings", "Collaboration Suite", ["Teams meeting audio not working", "Calendar invites not syncing", "Cannot share screen in meeting"])]),
    "Application Support": (10, "Software", [
        ("Business Application", "HR Portal", ["HR portal showing error", "Unable to submit timesheet", "Payslip not visible in portal"]),
        ("Business Application", "CRM Application", ["CRM records not saving", "CRM dashboard blank", "Application throws error on login"])]),
    "SAP Support": (7, "Software", [
        ("SAP", "SAP ERP", ["SAP transaction failing", "SAP authorization error", "Purchase order stuck in SAP", "SAP GUI not opening"])]),
    "Server and Infrastructure": (5, "Server", [
        ("Windows Server", "File Server", ["File server not reachable", "Disk space alert on server", "Server CPU usage very high"]),
        ("Linux Server", "Batch Server", ["Scheduled batch job did not run", "Linux server not responding"])]),
    "Database Support": (4, "Database", [
        ("Performance", "Oracle Database", ["Database query running slow", "Database connection timeout", "Report failing with database error"]),
        ("Availability", "SQL Server", ["SQL server down", "Replication lag alert on database"])]),
    "Cloud Platform": (3, "Cloud", [
        ("Compute", "Cloud Compute", ["Virtual machine not starting in cloud", "Cloud deployment pipeline failing"]),
        ("Storage", "Cloud Storage", ["Cannot access cloud storage bucket", "Cloud cost alert triggered"])]),
    "Security Operations": (2, "Security", [
        ("Phishing", "Email Gateway", ["Suspicious email received", "Clicked on a phishing link", "Antivirus detected malware"]),
        ("Endpoint", "Endpoint Protection", ["USB device blocked", "Unusual login alert on account"])]),
}
# Tickets that give no clue about the right team
VAGUE = ["System not working", "Need help urgently", "Getting an error", "Not able to work", "Same issue again", "Please check"]
# Tickets that several teams could receive
SHARED = {
    "Unable to access the application": ["Application Support", "Identity and Access", "Network Support"],
    "Everything is very slow today": ["Network Support", "End User Computing", "Database Support"],
    "Report is not loading": ["Application Support", "Database Support", "SAP Support"],
    "Login keeps failing": ["Identity and Access", "Application Support", "SAP Support"],
}
# The symptom looks like one team's work but another often finds the root cause
ROOT_CAUSE = {
    "Service Desk": "End User Computing", "End User Computing": "Application Support",
    "Network Support": "Server and Infrastructure", "Identity and Access": "Security Operations",
    "Email and Collaboration": "Identity and Access", "Application Support": "Database Support",
    "SAP Support": "Database Support", "Server and Infrastructure": "Cloud Platform",
    "Database Support": "Server and Infrastructure", "Cloud Platform": "Network Support",
    "Security Operations": "Email and Collaboration",
}
OPENERS = ["Hi team,", "Hello,", "User reports:", "Since this morning", "Since yesterday", "After the weekend", ""]
IMPACT = ["I cannot continue my work.", "Several people in my team are affected.", "This started suddenly.", "I already restarted once.", "Please help.", ""]
LOCATIONS = ["Gurugram", "Bengaluru", "Pune", "Hyderabad", "Noida", "Chennai", "Remote"]
DEPARTMENTS = ["Finance", "HR", "Sales", "Marketing", "Operations", "Engineering", "Legal"]
PRIORITIES = ["1 - Critical", "2 - High", "3 - Moderate", "4 - Low"]
COLUMNS = ["number", "created_at", "short_description", "description", "category", "subcategory",
           "configuration_item", "priority", "location", "caller_department",
           "initial_assignment_group", "reassignment_count", "assignment_group"]


def typo(text, rng):
    i = rng.randrange(1, len(text) - 1)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def make_incident(rng, names, weights):
    group = rng.choices(names, weights)[0]
    kind = rng.random()
    if kind < 0.08:  # vague
        short = rng.choice(VAGUE)
        _, category, topics = GROUPS[group]
        sub, ci, _ = rng.choice(topics)
    elif kind < 0.23:  # shared between teams
        short = rng.choice(list(SHARED))
        group = rng.choice(SHARED[short])
        _, category, topics = GROUPS[group]
        sub, ci, _ = rng.choice(topics)
    else:
        _, category, topics = GROUPS[group]
        sub, ci, shorts = rng.choice(topics)
        short = rng.choice(shorts)

    # Common for a few queues, rare elsewhere
    hidden = 0.22 if group in ("Application Support", "SAP Support", "Network Support") else 0.02
    if rng.random() < hidden:  # category and CI still describe the symptom
        group = ROOT_CAUSE[group]

    description = " ".join(p for p in [rng.choice(OPENERS), short.lower() + ".", rng.choice(IMPACT)] if p)
    if rng.random() < 0.05:
        short = typo(short, rng)

    # What was known when the ticket was logged: callers often choose badly
    chance = rng.random()
    if chance < 0.10:
        category, sub = "Inquiry", ""
    elif chance < 0.18:
        category, sub = rng.choice([g[1] for g in GROUPS.values()]), ""
    if rng.random() < 0.35:
        ci = ""

    # Current routing process: right first time about 75% of the time
    first, moves = group, 0
    if rng.random() < 0.25:
        wrong = [n for n in names if n != group]
        first = "Service Desk" if group != "Service Desk" and rng.random() < 0.4 else rng.choice(wrong)
        moves = rng.choices([1, 2, 3], [75, 20, 5])[0]

    return [short, description, category, sub, ci, rng.choices(PRIORITIES, [3, 15, 55, 27])[0],
            rng.choice(LOCATIONS), rng.choice(DEPARTMENTS), first, moves, group]


def main():
    rng = random.Random(SEED)
    names = list(GROUPS)
    weights = [GROUPS[n][0] for n in names]
    start = datetime(2026, 8, 1)
    seconds = int((datetime(2026, 12, 1) - start).total_seconds())
    times = sorted(rng.randrange(seconds) for _ in range(ROWS))

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for i, offset in enumerate(times, 1):
            writer.writerow([f"INC{i:07d}", start + timedelta(seconds=offset), *make_incident(rng, names, weights)])
    print(f"Wrote {ROWS:,} incidents to {OUT}")


if __name__ == "__main__":
    main()
