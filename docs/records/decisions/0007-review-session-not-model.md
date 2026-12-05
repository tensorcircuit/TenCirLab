# 0007. Review in a Separate Session, Not a Different Model

Date: 2026-12-05. Status: accepted.

The review rule in `docs/autonomy.md` required the reviewer to run a different model than the author, in a session that does not share the author's context. The owner dropped the model condition: the review's independence comes from the session that does not share the author's context, and the project treats such a session as sufficient for the review gate. The old condition only restricted which model could review, for a reason the project no longer holds.

The rule now asks for one complete review in a separate session that does not share the author's context. The `review-pr` skill's description and step 3 of the `reproduce-paper` skill state the same, and the historical records are left as written.

The alternative was to require a different model only when one is available, which keeps two rules for one property and makes the weaker one ambiguous.
