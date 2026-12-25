# Deploying to Streamlit Community Cloud

The app is compatible: it needs no database or system packages, the model file is about 0.2 MB, and nothing is trained at start-up. Nothing in this repository deploys by itself.

## Steps

1. Push the repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), choose **Create app**, then **Yup, I have an app**.
3. Select the repository and branch, and set the main file to `app.py`.
4. Open **Advanced settings**:
   - Python version: **3.12** or **3.13** (both are covered by CI).
   - Secrets: `upload_password = "a long random password"`. Leave this out to keep uploads locked.
5. Save and deploy. Dependencies come from `requirements.txt`.

Afterwards, check that every page opens, that **Prioritize customers** asks for the password, and that the sample export downloads. To roll back, revert the commit on the deployed branch.

## Before real customer data goes in

A shared password is enough for a demo. It is not real access control: there are no user accounts, no audit log and no lockout after repeated guesses. For real customer data:

- make the app private, or use Streamlit's built-in sign-in with your identity provider;
- check that hosting is allowed under your data policy (Community Cloud runs in the United States);
- consider running it inside your own network instead: `streamlit run app.py`.

## What the app does with uploads

- Files are limited to 10 MB and 50,000 rows, and every column is validated before scoring.
- They are held in memory for the session. The app does not write them to disk, cache them or log them.
- Error details are hidden from the browser, so customer values cannot leak through a stack trace.
- In exports, text that a spreadsheet would run as a formula is neutralized.

## Updating the model

Run `python scripts/train.py`, review the changes in `reports/`, run `pytest`, and commit `models/` and `reports/` together. The app refuses to load a model whose checksum does not match `models/metadata.json`.
