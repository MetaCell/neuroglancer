/**
 * @license
 * Copyright 2026 Google Inc.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file Uses the personal CATMAID API token kept in local storage, otherwise
 * an anonymous token. Asks the user for a personal token when the anonymous
 * endpoint is missing or the server rejects the current token.
 */

import {
  CredentialsProvider,
  makeCachedCredentialsGetter,
} from "#src/credentials_provider/index.js";
import type { CatmaidToken } from "#src/datasource/catmaid/api.js";
import { StatusMessage } from "#src/status.js";
import { scopedAbortCallback } from "#src/util/abort.js";
import { fetchOk, HttpError } from "#src/util/http_request.js";
import { ProgressSpan } from "#src/util/progress_listener.js";

const CATMAID_TOKEN_STORAGE_PREFIX = "neuroglancer:catmaid:api-token:v1:";

export function getCatmaidTokenStorageKey(serverUrl: string) {
  return `${CATMAID_TOKEN_STORAGE_PREFIX}${serverUrl}`;
}

function getBrowserTokenStorage(): Storage | undefined {
  try {
    return sessionStorage;
  } catch {
    return undefined;
  }
}

async function getAnonymousToken(
  serverUrl: string,
  signal: AbortSignal,
): Promise<CatmaidToken> {
  const tokenUrl = `${serverUrl}/accounts/anonymous-api-token`;

  const response = await fetchOk(tokenUrl, {
    method: "GET",
    signal: signal,
  });

  const payload = await response.json();
  if (
    typeof payload === "object" &&
    payload !== null &&
    typeof payload.token === "string"
  ) {
    return { token: payload.token, kind: "anonymous" };
  }
  throw new Error(
    `Unexpected response from ${tokenUrl}: ${JSON.stringify(payload)}`,
  );
}

function requestPersonalToken(
  serverUrl: string,
  signal: AbortSignal,
): Promise<string> {
  signal.throwIfAborted();
  const status = new StatusMessage(/*delay=*/ false, /*modal=*/ true);
  status.setPreventFocusChangeOnMouseDown(false);

  const form = document.createElement("form");
  const instructions = document.createElement("p");
  instructions.append(
    `A personal CATMAID API token is required for ${serverUrl}. `,
  );
  const serverLink = document.createElement("a");
  serverLink.href = serverUrl;
  serverLink.target = "_blank";
  serverLink.rel = "noopener noreferrer";
  serverLink.textContent = "Open CATMAID";
  instructions.append(
    serverLink,
    " and use the account menu to obtain an API token.",
  );
  form.appendChild(instructions);

  const tokenLabel = document.createElement("label");
  tokenLabel.textContent = "API token: ";
  const tokenInput = document.createElement("input");
  tokenInput.type = "password";
  tokenInput.autocomplete = "off";
  tokenInput.spellcheck = false;
  tokenInput.setAttribute("aria-label", "CATMAID API token");
  tokenLabel.appendChild(tokenInput);
  form.appendChild(tokenLabel);

  const submitButton = document.createElement("button");
  submitButton.type = "submit";
  submitButton.textContent = "Use token";
  form.appendChild(submitButton);

  const errorMessage = document.createElement("span");
  errorMessage.setAttribute("role", "alert");
  form.appendChild(errorMessage);
  status.element.replaceChildren(form);
  status.setVisible(true);

  const { promise, resolve, reject } = Promise.withResolvers<string>();
  const abortCleanup = scopedAbortCallback(signal, (reason) => {
    status.dispose();
    reject(reason);
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const token = tokenInput.value.trim();
    if (token.length === 0) {
      errorMessage.textContent = " Enter a non-empty API token.";
      tokenInput.focus();
      return;
    }
    abortCleanup?.[Symbol.dispose]();
    status.dispose();
    resolve(token);
  });
  tokenInput.focus();
  return promise;
}

export class CatmaidCredentialsProvider extends CredentialsProvider<CatmaidToken> {
  private generation = 0;
  private personalToken: string | undefined;
  private readonly storageKey: string;

  private readonly tokenStorage = getBrowserTokenStorage();

  constructor(public readonly serverUrl: string) {
    super();
    this.storageKey = getCatmaidTokenStorageKey(serverUrl);
  }

  private getStoredPersonalToken() {
    if (this.personalToken !== undefined) return this.personalToken;
    try {
      const token = this.tokenStorage?.getItem(this.storageKey)?.trim();
      if (token) {
        this.personalToken = token;
        return token;
      }
    } catch {
      // Browser storage can be disabled, and then only the in-memory token is kept.
    }
    return undefined;
  }

  private storePersonalToken(token: string) {
    this.personalToken = token;
    try {
      this.tokenStorage?.setItem(this.storageKey, token);
    } catch {
      // Browser storage is unavailable.
    }
  }

  private clearPersonalToken(token: string) {
    if (this.personalToken === token) {
      this.personalToken = undefined;
    }
    try {
      if (this.tokenStorage?.getItem(this.storageKey) === token) {
        this.tokenStorage.removeItem(this.storageKey);
      }
    } catch {
      // Browser storage is unavailable.
    }
  }

  private async requestAndStorePersonalToken(
    signal: AbortSignal,
  ): Promise<CatmaidToken> {
    const token = await requestPersonalToken(this.serverUrl, signal);
    this.storePersonalToken(token);
    return { token, kind: "personal" };
  }

  private async getInitialCredentials(
    signal: AbortSignal,
  ): Promise<CatmaidToken> {
    const storedToken = this.getStoredPersonalToken();
    if (storedToken !== undefined)
      return { token: storedToken, kind: "personal" };

    try {
      return await getAnonymousToken(this.serverUrl, signal);
    } catch (error) {
      if (!(error instanceof HttpError) || error.status !== 404) throw error;
      return this.requestAndStorePersonalToken(signal);
    }
  }

  get = makeCachedCredentialsGetter<CatmaidToken>(
    async (invalidCredentials, options) => {
      using _span = new ProgressSpan(options.progressListener, {
        message: `Requesting CATMAID access token from ${this.serverUrl}`,
      });

      let credentials: CatmaidToken;
      if (invalidCredentials === undefined) {
        credentials = await this.getInitialCredentials(options.signal);
      } else {
        if (invalidCredentials.credentials.kind === "personal") {
          this.clearPersonalToken(invalidCredentials.credentials.token);
        }
        credentials = await this.requestAndStorePersonalToken(options.signal);
      }

      return { generation: ++this.generation, credentials };
    },
  );
}
