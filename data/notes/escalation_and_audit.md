# Escalation & Data Audit Rules
Tags: escalation, referral, audit, sql, review_queue

## Triage Escalation Thresholds
Referable scans or scans with grading confidence below 0.65 must be escalated to review_queue with high or medium priority.
Never silently overwrite a verified triage record without explicit approval (approved=True).

## SQL and Data Audit Checklist
Verify that every row in triage_results references a valid scan_id in patients_or_scans.
Check that pending_review scans have a corresponding entry in review_queue and valid confidence scores between 0.0 and 1.0.
