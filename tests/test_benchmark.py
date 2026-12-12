from benchmarks.run import prf, score, stats


def test_field_scoring_penalizes_wrong_value_as_fp_and_fn_and_ignores_missing():
    truth = {"project_name": "بهار", "bank_account_number": "001", "number_of_services": 7}
    pred = {"project_name": "بهار", "bank_account_number": "1", "number_of_services": None}
    counted = score(pred, truth)
    assert counted["project_name"] == [1, 0, 0]
    assert counted["bank_account_number"] == [0, 1, 1]
    assert counted["number_of_services"] == [0, 0, 1]
    assert counted["phone"] == [0, 0, 0]
    assert prf([1, 1, 2])["f1"] == 0.4


def test_percentile_reports_sample_count_and_absence():
    assert stats([1, 2, 3]) == {"n": 3, "p50": 2.0, "p95": 2.9}
    assert stats([]) == {"n": 0, "p50": None, "p95": None}
