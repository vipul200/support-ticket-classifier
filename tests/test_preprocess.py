from ticket_classifier.preprocess import clean_text, mask_pii


def test_mask_pii_replaces_email_card_phone_url():
    out = mask_pii("mail a.b@x.com card 4111 1111 1111 1111 call +44 20 7946 0958 see https://x.io/a")
    assert "<EMAIL>" in out and "<CARD>" in out and "<PHONE>" in out and "<URL>" in out
    assert "a.b@x.com" not in out and "4111" not in out


def test_clean_text_normalises_case_whitespace_and_signoff():
    assert clean_text("  Hello   THERE\n\nRegards, Sam") == "hello there"


def test_clean_text_handles_none_and_empty():
    assert clean_text("") == ""
    assert clean_text(None) == ""  # type: ignore[arg-type]
