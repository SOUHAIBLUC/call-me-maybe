from src.constrained_decoding import (
    choose_next_number_token,
    choose_next_string_token,
    generate_number,
    generate_string,
    is_valid_number_token,
    is_valid_string_token,
    update_number_state,
    update_string_state,
)


def test_start_state_accepts_digits_minus_and_negative_numbers():
    assert is_valid_number_token("START", "3") is True
    assert is_valid_number_token("START", "123") is True
    assert is_valid_number_token("START", "-") is True
    assert is_valid_number_token("START", "-3") is True
    assert is_valid_number_token("START", "-42") is True
    assert is_valid_number_token("START", ".") is False
    assert is_valid_number_token("START", "abc") is False


def test_choose_next_number_token_prefers_valid_token():
    id_to_token = {0: "3", 1: "-", 2: ".", 3: "x"}
    logits = [0.1, 0.9, 0.8, 0.2]

    token_id, token_str = choose_next_number_token("START", id_to_token, logits)

    assert token_id == 1
    assert token_str == "-"


def test_update_number_state_transitions_correctly():
    assert update_number_state("START", "3") == "INTEGER"
    assert update_number_state("START", "-") == "MINUS"
    assert update_number_state("MINUS", "3") == "INTEGER"
    assert update_number_state("INTEGER", ".") == "DECIMAL_POINT"
    assert update_number_state("INTEGER", ",") == "DONE"
    assert update_number_state("DECIMAL_POINT", "3") == "DECIMAL"
    assert update_number_state("DECIMAL", "}") == "DONE"


def test_generate_number_stops_when_done():
    id_to_token = {0: "3", 1: "-", 2: ".", 3: ","}

    class EncodedIds:
        def __init__(self, values):
            self._values = values

        def tolist(self):
            return self._values

    class DummyModel:
        def encode(self, text):
            return [EncodedIds(list(range(len(text) + 1)))]

        def get_logits_from_input_ids(self, input_ids):
            return [0.1, 0.9, 0.1, 0.8]

    value, stopping_token = generate_number("", id_to_token, DummyModel())

    assert value == "-3"
    assert stopping_token == ","


def test_string_state_accepts_quotes_and_content():
    assert is_valid_string_token("STRING_START", '"') is True
    assert is_valid_string_token("STRING", "Alice") is True
    assert is_valid_string_token("STRING", '"') is True
    assert is_valid_string_token("STRING", "\\") is True
    assert is_valid_string_token("STRING", ",") is True


def test_generate_string_returns_literal_and_stopping_token():
    id_to_token = {0: '"', 1: "A", 2: "l", 3: "i", 4: "c", 5: "e", 6: ","}

    class EncodedIds:
        def __init__(self, values):
            self._values = values

        def tolist(self):
            return self._values

    class DummyModel:
        def encode(self, text):
            return [EncodedIds(list(range(len(text) + 1)))]

        def get_logits_from_input_ids(self, input_ids):
            return [0.1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]

    value, stopping_token = generate_string("", id_to_token, DummyModel())

    assert value == "Alice"
    assert stopping_token == ","
