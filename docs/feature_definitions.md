# Feature Definitions

This document details all **28 deterministic, URL-only features** implemented in `src/feature_extraction.py` in accordance with `AGENTS.md` §4 and frozen Decision **D1 Option A**.

All features are extracted exclusively from the URL string without WHOIS, DNS resolution, HTTP requests, page rendering, or network calls.

---

## Summary of Feature Groups

| Group | Count | Feature Names | Description |
|---|---|---|---|
| **1. Length** | 4 | `url_length`, `host_length`, `path_length`, `query_length` | Character counts of complete URL and distinct structural components. |
| **2. Host Structure** | 9 | `subdomain_count`, `dot_count`, `hyphen_count_host`, `hyphen_count_total`, `host_is_ip`, `punycode_present`, `has_port`, `tld_category`, `host_entropy` | Hostname anatomy, IP indicators, character entropy, and top-level domain classification. |
| **3. Characters** | 10 | `at_count`, `question_count`, `equals_count`, `ampersand_count`, `percent_count`, `slash_count`, `digit_count`, `digit_ratio`, `letter_ratio`, `longest_digit_run` | Punctuation counts, encoding symbols, digit/letter ratios, and contiguous numeric runs. |
| **4. Structure** | 3 | `path_depth`, `query_param_count`, `double_slash_path` | URL path nesting, query parameter volume, and open-redirect path evasion markers. |
| **5. Patterns** | 2 | `is_url_shortener`, `suspicious_keyword_count` | Known shortening service lookup and security keyword token frequency. |
| **Total** | **28** | | |

*Note on Scheme & WWW:* In strict accordance with **Decision D1 Option A**, scheme indicators (`http://`, `https://`) and the `www.` prefix are excluded from core feature extraction after empirical audit demonstrated they represented collection artifacts (e.g. 100% presence in Source B benign URLs).

---

## Detailed Feature Catalog

### 1. Length Features

#### 1. `url_length`
- **Component:** Entire URL (after fragment removal)
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `len(url)`
- **Cybersecurity Rationale:** Phishing URLs frequently exceed benign URL lengths due to embedded tracking tokens, nested redirection parameters, or attempts to push the actual domain out of view in mobile browser address bars.

#### 2. `host_length`
- **Component:** Hostname / Netloc
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `len(parsed.hostname)`
- **Cybersecurity Rationale:** Attackers create excessively long hostnames to embed multiple brand names and deceptive subdomains (e.g., `paypal-security-update-account.com`).

#### 3. `path_length`
- **Component:** URL Path
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `len(parsed.path)`
- **Cybersecurity Rationale:** Compromised servers often host phishing templates deep inside existing directory hierarchies or obscure multi-tier folders.

#### 4. `query_length`
- **Component:** URL Query String
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `len(parsed.query)`
- **Cybersecurity Rationale:** Phishing kits pass base64-encoded email strings, affiliate campaign identifiers, and dynamic exfiltration keys via the query string.

---

### 2. Host Structure Features

#### 5. `subdomain_count`
- **Component:** Hostname (excluding registered domain and public suffix)
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `len(tldextract.subdomain.split('.'))` if subdomain non-empty else `0`
- **Cybersecurity Rationale:** Subdomain spoofing prepends familiar brand tokens (e.g. `chase.com.security.attackersite.com`) to mislead users into believing they are accessing a legitimate service.

#### 6. `dot_count`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `url.count('.')`
- **Cybersecurity Rationale:** An unusually high number of dots indicates chained subdomains, IP addresses in paths, or multi-level file spoofing (`login.html.php`).

#### 7. `hyphen_count_host`
- **Component:** Hostname
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `host.count('-')`
- **Cybersecurity Rationale:** Legitimate brand hostnames rarely contain multiple hyphens. Hyphens are common in typosquatting and combo-squatting domains (`apple-id-verify.com`).

#### 8. `hyphen_count_total`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `url.count('-')`
- **Cybersecurity Rationale:** Captures total hyphenation across slugs and paths, which phishing campaigns use to create pseudo-legitimate reading URLs.

#### 9. `host_is_ip`
- **Component:** Hostname
- **Data Type:** Binary (0 or 1)
- **Formula:** `1` if hostname matches IPv4 regex or IPv6 format else `0`
- **Cybersecurity Rationale:** Legitimate public web applications almost never direct users to raw IP addresses. Hosting on raw IPs is an indicator of ephemeral command-and-control (C2) or fast-flux phishing hosts.

#### 10. `punycode_present`
- **Component:** Hostname
- **Data Type:** Binary (0 or 1)
- **Formula:** `1` if `'xn--'` in hostname else `0`
- **Cybersecurity Rationale:** Internationalized Domain Names (IDNs) with punycode encoding are utilized in homograph attacks to substitute visually indistinguishable Cyrillic/Greek characters for Latin brand characters (e.g. `аррӏе.com`).

#### 11. `has_port`
- **Component:** Hostname / Authority
- **Data Type:** Binary (0 or 1)
- **Formula:** `1` if explicit port is present else `0`
- **Cybersecurity Rationale:** Standard web traffic uses standard ports (80/443). Phishing deployments on compromised personal servers or alternate admin ports (e.g., `:8080`, `:8443`, `:8888`) stand out with explicit port declarations.

#### 12. `tld_category`
- **Component:** Public Suffix
- **Data Type:** Categorical string (`com`, `io`, `dev`, ..., `other`, `none`)
- **Formula:** Matched against top-20 TLDs defined in `config/features.yaml`, mapped to `'other'` if recognized but outside top-20, or `'none'` if absent.
- **Cybersecurity Rationale:** Certain generic and country-code TLDs (`.top`, `.xyz`, `.cfd`, `.link`) offer low-cost or free registration without strict abuse vetting, making them disproportionately favored by phishing operations compared to `.gov` or `.edu`.

#### 13. `host_entropy`
- **Component:** Hostname
- **Data Type:** Float ($\ge 0.0$)
- **Formula:** Shannon entropy: $H(X) = -\sum_{i} P(x_i) \log_2 P(x_i)$ over hostname characters.
- **Cybersecurity Rationale:** Algorithmic Domain Generation Algorithms (DGAs) and automated disposable domains exhibit higher character uncertainty and entropy than human-designed brand names.

---

### 3. Character Distribution Features

#### 14. `at_count`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `url.count('@')`
- **Cybersecurity Rationale:** Standard URL syntax treats text before `@` as username/credentials. Phishers use `http://brand.com@evil.com` to deceive human readers while the browser connects to `evil.com`.

#### 15. `question_count`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `url.count('?')`
- **Cybersecurity Rationale:** The question mark starts the query string. Multiple question marks indicate parameter stuffing, path truncation attempts, or script injection.

#### 16. `equals_count`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `url.count('=')`
- **Cybersecurity Rationale:** Query parameters assign values with `=`. Phishing kits passing multiple exfiltration arguments or redirection chains exhibit elevated `=` counts.

#### 17. `ampersand_count`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `url.count('&')`
- **Cybersecurity Rationale:** Parameter delimiter in query strings. Correlates with complex parameter passing in phishing lures.

#### 18. `percent_count`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `url.count('%')`
- **Cybersecurity Rationale:** The `%` character introduces hexadecimal URL-encoded bytes (e.g. `%20` for space). Heavy percent-encoding is an obfuscation method used to bypass keyword filters.

#### 19. `slash_count`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `url.count('/')`
- **Cybersecurity Rationale:** Tracks path complexity and nesting depth.

#### 20. `digit_count`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** Total number of numeric characters `[0-9]` in URL.
- **Cybersecurity Rationale:** Phishing URLs frequently contain numeric IP addresses, epoch timestamps, or random generated hash strings.

#### 21. `digit_ratio`
- **Component:** Full URL
- **Data Type:** Float ($0.0 \le r \le 1.0$)
- **Formula:** `digit_count / url_length` (0.0 if length is 0)
- **Cybersecurity Rationale:** Normalizes digit prevalence against length, identifying URLs dominated by numeric tokens.

#### 22. `letter_ratio`
- **Component:** Full URL
- **Data Type:** Float ($0.0 \le r \le 1.0$)
- **Formula:** `alpha_count / url_length` (0.0 if length is 0)
- **Cybersecurity Rationale:** Measures the proportion of alphabetic characters. A low letter ratio indicates heavy punctuation, obfuscation, or numeric encoding.

#### 23. `longest_digit_run`
- **Component:** Full URL
- **Data Type:** Integer ($\ge 0$)
- **Formula:** Maximum length of contiguous numeric digits in URL.
- **Cybersecurity Rationale:** Captures telephone numbers, bank account numbers, or long numeric session tokens embedded in malicious lures.

---

### 4. Structural Features

#### 24. `path_depth`
- **Component:** URL Path
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `len([seg for seg in path.split('/') if seg])`
- **Cybersecurity Rationale:** Deep hierarchical nesting separates compromised web hosts from standard corporate landing pages.

#### 25. `query_param_count`
- **Component:** URL Query
- **Data Type:** Integer ($\ge 0$)
- **Formula:** `len([p for p in query.split('&') if p])` if query present else `0`
- **Cybersecurity Rationale:** Captures the number of distinct query arguments passed to the destination script.

#### 26. `double_slash_path`
- **Component:** URL Path
- **Data Type:** Binary (0 or 1)
- **Formula:** `1` if `'//'` in `parsed.path` else `0`
- **Cybersecurity Rationale:** A double slash within the path is a well-known open-redirect and protocol-relative evasion technique used to bypass naive domain parsers.

---

### 5. Pattern Features

#### 27. `is_url_shortener`
- **Component:** Hostname and Registered Domain
- **Data Type:** Binary (0 or 1)
- **Formula:** `1` if hostname or registered domain matches the configured shortener list (`config/features.yaml`) else `0`
- **Cybersecurity Rationale:** URL shorteners (`bit.ly`, `tinyurl.com`, `t.co`) conceal the actual destination host and are routinely exploited in phishing campaigns distributed via SMS and social media.

#### 28. `suspicious_keyword_count`
- **Component:** Full URL (lowercased)
- **Data Type:** Integer ($\ge 0$)
- **Formula:** Sum of occurrences of keywords (`login`, `verify`, `secure`, `account`, `update`, `signin`, `bank`, `confirm`) defined in `config/features.yaml`.
- **Cybersecurity Rationale:** Phishing attacks fundamentally rely on social engineering lures that impersonate authentication, account security, and financial verification portals.

---

## Technical Invariants and Safety
1. **Zero Network Dependence:** No feature extracts information from WHOIS, DNS records, SSL/TLS certificates, or HTTP headers. All calculations are strictly deterministic string transformations.
2. **PSL Compliance:** Registered domain and TLD extraction use `tldextract` with its bundled Public Suffix List snapshot, preventing unexpected external network lookups.
3. **Robustness:** All extractors handle edge cases (empty strings, whitespace, pure IPs, missing schemes, long strings) without raising unhandled exceptions.
