# @license
# Copyright 2026 Google Inc.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io
import json
import urllib.error
from unittest import mock

import pytest
from neuroglancer import catmaid_credentials


def get_credentials(provider, invalid_generation=None):
    return provider.get(invalid_generation).result(timeout=2)


def test_runtime_token_precedes_environment(monkeypatch):
    server_url = "https://runtime-token.catmaid.example"
    monkeypatch.setenv(
        "CATMAID_CREDENTIALS", json.dumps({server_url: "environment-token"})
    )
    catmaid_credentials.set_token(server_url + "/", " runtime-token ")
    try:
        provider = catmaid_credentials.CatmaidCredentialsProvider(
            {"serverUrl": server_url}
        )
        assert get_credentials(provider)["credentials"] == {
            "token": "runtime-token",
            "kind": "personal",
        }
    finally:
        catmaid_credentials.set_token(server_url, None)


def test_environment_token_ignores_trailing_slash_and_whitespace(monkeypatch):
    server_url = "https://environment-token.catmaid.example"
    monkeypatch.setenv(
        "CATMAID_CREDENTIALS",
        json.dumps({server_url + "/": " environment-token "}),
    )
    provider = catmaid_credentials.CatmaidCredentialsProvider(
        {"serverUrl": server_url + "/"}
    )

    assert get_credentials(provider)["credentials"] == {
        "token": "environment-token",
        "kind": "personal",
    }


def test_anonymous_token_is_used_without_configuration(monkeypatch):
    server_url = "https://anonymous.catmaid.example"
    monkeypatch.delenv("CATMAID_CREDENTIALS", raising=False)
    provider = catmaid_credentials.CatmaidCredentialsProvider(
        {"serverUrl": server_url + "/"}
    )
    response = io.BytesIO(json.dumps({"token": "anonymous-token"}).encode())

    with mock.patch(
        "neuroglancer.catmaid_credentials.urllib.request.urlopen",
        return_value=response,
    ) as urlopen:
        credentials = get_credentials(provider)

    assert credentials["credentials"] == {
        "token": "anonymous-token",
        "kind": "anonymous",
    }
    urlopen.assert_called_once()
    assert urlopen.call_args.args[0] == server_url + "/accounts/anonymous-api-token"


def test_rejected_personal_token_requires_reconfiguration(monkeypatch):
    server_url = "https://rejected-token.catmaid.example"
    monkeypatch.setenv(
        "CATMAID_CREDENTIALS", json.dumps({server_url: "rejected-token"})
    )
    provider = catmaid_credentials.CatmaidCredentialsProvider({"serverUrl": server_url})
    credentials = get_credentials(provider)

    with pytest.raises(RuntimeError, match="was rejected"):
        get_credentials(provider, credentials["generation"])


def test_malformed_environment_configuration_is_rejected(monkeypatch):
    monkeypatch.setenv("CATMAID_CREDENTIALS", "[]")
    provider = catmaid_credentials.CatmaidCredentialsProvider(
        {"serverUrl": "https://invalid-config.catmaid.example"}
    )

    with pytest.raises(RuntimeError, match="must be a JSON object"):
        get_credentials(provider)


def test_personal_token_set_after_anonymous_rejection_is_used(monkeypatch):
    server_url = "https://anonymous-rejected.catmaid.example"
    monkeypatch.delenv("CATMAID_CREDENTIALS", raising=False)
    provider = catmaid_credentials.CatmaidCredentialsProvider({"serverUrl": server_url})
    response = io.BytesIO(json.dumps({"token": "anonymous-token"}).encode())
    with mock.patch(
        "neuroglancer.catmaid_credentials.urllib.request.urlopen",
        return_value=response,
    ):
        anonymous = get_credentials(provider)
    with pytest.raises(RuntimeError, match="requires a personal API token"):
        get_credentials(provider, anonymous["generation"])

    catmaid_credentials.set_token(server_url, "personal-token")
    try:
        assert get_credentials(provider, anonymous["generation"])["credentials"] == {
            "token": "personal-token",
            "kind": "personal",
        }
    finally:
        catmaid_credentials.set_token(server_url, None)


def test_new_personal_token_replaces_a_rejected_one(monkeypatch):
    server_url = "https://replaced-token.catmaid.example"
    monkeypatch.delenv("CATMAID_CREDENTIALS", raising=False)
    catmaid_credentials.set_token(server_url, "rejected-token")
    try:
        provider = catmaid_credentials.CatmaidCredentialsProvider(
            {"serverUrl": server_url}
        )
        rejected = get_credentials(provider)
        with pytest.raises(RuntimeError, match="was rejected"):
            get_credentials(provider, rejected["generation"])

        catmaid_credentials.set_token(server_url, "replacement-token")

        assert get_credentials(provider, rejected["generation"])["credentials"] == {
            "token": "replacement-token",
            "kind": "personal",
        }
    finally:
        catmaid_credentials.set_token(server_url, None)


def test_missing_anonymous_token_endpoint_explains_both_causes(monkeypatch):
    server_url = "https://no-anonymous.catmaid.example"
    monkeypatch.delenv("CATMAID_CREDENTIALS", raising=False)
    provider = catmaid_credentials.CatmaidCredentialsProvider({"serverUrl": server_url})
    token_url = server_url + "/accounts/anonymous-api-token"

    with mock.patch(
        "neuroglancer.catmaid_credentials.urllib.request.urlopen",
        side_effect=urllib.error.HTTPError(token_url, 404, "Not Found", {}, None),
    ):
        with pytest.raises(RuntimeError) as error:
            get_credentials(provider)

    assert "is not a CATMAID server" in str(error.value)
    assert "gives no anonymous token" in str(error.value)
    assert "set_catmaid_token" in str(error.value)
