# BMAB import notes

If the Streamlit app or script returns HTTP 403, the BMAB site is blocking automated access.

Try:
1. `python scripts/update_bmab_players.py`
2. If that still fails, open https://bgmastersab.com/ratings manually in a browser.
3. Copy/export the table manually into `data/processed/bmab_players.csv`, keeping the expected columns:
   - PlayerName
   - BMABName
   - BMABNo
   - BMABTitle
   - BMABCountry
   - BMABLast300PR
   - BMABExperiencePoints
   - BMABRating
   - BMABExperience
   - BMABMatched
   - MatchConfidence
   - ManualValidated
