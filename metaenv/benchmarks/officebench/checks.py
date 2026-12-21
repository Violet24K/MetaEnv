"""Task checks for OfficeBench episodes: upstream's checks, and the same checks with the email defect removed.

This file is not among the sources the optimizer can read (optimizer.py: READABLE).

Two outcomes are stored for every episode:

    is_pass       upstream's checks (utils/evaluate.py) exactly as they are.
    is_pass_fix   the same checks, except that `evaluate_contain` with `doc_type: email` reads the emails of the
                  stored testbed. This is the outcome the paper reports.

Why the second one exists. Upstream's `evaluate_contain` for emails calls
`email_list_emails.list_emails(username, testbed_dir, -1)`, and that function reads the literal path
`/testbed/emails/<username>` instead of `testbed_dir`. The checks run on the host (in upstream's evaluation.py as
well), where `/testbed` does not exist, so the email text is always "No emails found." and the check fails whatever
the agent sent; its fallback loop over accounts also uses an unbound name and raises. 49 of the 300 task instances
have such a check. `_email_contain` reads `<testbed>/emails/<account>/*.eml` and applies upstream's own text
matching (`_evaluate_contain_text`) to the same text layout that `list_emails` prints. Nothing else is changed.

The functions here need the upstream source tree on sys.path (they import its `utils.evaluate` and apps).
"""

import glob
import os


def _email_contain(ev, testbed, args):
    """evaluate_contain for doc_type 'email' with two upstream defects removed: list_emails reads the literal
    /testbed/emails (absent on the host, so the content is always 'No emails found.'), and the fallback loop over
    accounts uses an unbound name. Same matching and same text layout as upstream."""
    from email import policy as epolicy
    from email.parser import BytesParser
    from apps.email_app.email_list_emails import get_email_content
    user, root = args["username"], os.path.join(testbed, "emails")
    accounts = sorted(os.listdir(root)) if os.path.isdir(root) else []
    pick = user if user in accounts else user.lower() if user.lower() in accounts else next(
        (a for a in accounts if user.lower() in a.lower()), None)
    text = ""
    for f in sorted(glob.glob(os.path.join(root, glob.escape(pick), "*.eml"))) if pick else []:
        try:
            m = BytesParser(policy=epolicy.default).parsebytes(open(f, "rb").read())
            text += (f"Email ID: {os.path.basename(f)}\nFrom: {m['From']}\nTo: {m['To']}\nSubject: {m['Subject']}\n"
                     f"Content: {get_email_content(m)}\n" + "-" * 50 + "\n")
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    return ev._evaluate_contain_text(text or "No emails found.", args)


def evaluate(config, testbed, fix=False):
    """fix=False: upstream checks unchanged. fix=True: email content checks read the stored testbed."""
    import utils.evaluate as ev
    try:
        for item in config["evaluation"]:
            if fix and item["function"] == "evaluate_contain" and item["args"].get("doc_type") == "email":
                ok = _email_contain(ev, testbed, item["args"])
            else:
                ok = getattr(ev, item["function"])(testbed, item["args"])
            if not ok:
                return False, item["function"]
        return True, None
    except Exception as e:  # pylint: disable=broad-exception-caught
        return False, f"error: {e}"[:300]


def outcomes(config, testbed):
    """The outcome fields of a result row."""
    res = {}
    res["is_pass"], res["failed_check"] = evaluate(config, testbed)
    res["is_pass_fix"], res["failed_check_fix"] = evaluate(config, testbed, fix=True)
    return res
