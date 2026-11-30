- **C-A-c · what anchor OK means (mandatory; resolved by ruling C4, provisional).** The texts
  disagreed. The scorecard's docstring (scorecard.py:53-56), experiment-design §9 ("anchor cell
  proves our code is sound") and research-question §5 say a passing anchor rules out the code as
  the cause of an L1 failure. Outline §4 B3, Methods §4.2.7 and `figures.md` (F5, F8) say it does
  not. The ruling takes the narrower reading; the code's docstring is not paper text.
  - With T-A-2: "A passing anchor makes an implementation fault less likely as the cause of an L1
    failure, but it does not rule one out. The evidence that the code implements the theory's
    specification is the oracle comparison against the released code and the clean-room
    re-implementations (Appendix D)."
  - With T-A-1 or T-A-3: "The anchor therefore does not make an implementation fault less likely.
    The evidence for the implementation rests on the oracle comparison and the clean-room
    re-implementations alone (Appendix D)."
