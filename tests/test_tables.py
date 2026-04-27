from cloudpss_psa_core.tables import table_rows


def test_table_rows_converts_columns_to_row_dicts():
    table = {
        "data": {
            "columns": [
                {"name": "Bus", "data": ["B1", "B2"]},
                {"name": "Vm", "data": [1.0, 0.98]},
            ]
        }
    }
    rows = table_rows(table)
    assert rows == [{"Bus": "B1", "Vm": 1.0}, {"Bus": "B2", "Vm": 0.98}]
