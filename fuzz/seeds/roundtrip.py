#!/usr/bin/env python3
"""Write realistic database string columns as seed inputs for the `roundtrip` fuzz target.

    python3 fuzz/seeds/roundtrip.py [OUT_DIR]   # default: fuzz/corpus/roundtrip

Each file is the target's 48-byte settings header with bit 0 of byte 0 set (literal column),
then the column's rows joined with 0x1E. The rest of the header is random, so each column is
tried with different symbol-table sizes, checksums, seeds, NULL densities, sorting and repetition.
Output is deterministic. Standard library only.
"""

import base64
import datetime
import hashlib
import ipaddress
import json
import pathlib
import random
import sys
import unicodedata
import urllib.parse
import uuid
import zlib

HEADER_LEN = 48
ROW_SEPARATOR = b"\x1e"
MAX_BODY_BYTES = 64 * 1024
# Row counts per variant: tiny (SIMD and group edges), one block of groups, larger.
ROW_COUNTS = [(1, 17), (40, 130), (200, 700)]
# Variant 2 of every column swaps a few rows for these, as dirty real columns do.
DIRTY = ["", "N/A", "n/a", "NULL", "null", "None", "nil", "-", "?", "unknown", "#N/A", "\\N", " ", "0", "TBD"]

COLUMNS = {}


def column(fn):
    COLUMNS[fn.__name__] = fn
    return fn


# ---------------------------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------------------------

DIGITS = "0123456789"
HEX = "0123456789abcdef"
ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
UPPER_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
URL_SAFE = ALNUM + "_-"

FIRST = ["James", "Mary", "Wei", "Fatima", "José", "Zoë", "Ольга", "Søren", "Nguyễn", "Aarav", "Chloé",
         "Mohammed", "Yuki", "Björn", "Siobhán", "Kwame", "Łukasz", "Mário", "Ngozi", "Ayşe", "Priya",
         "Hiroshi", "Esmé", "Dmitri", "Leilani", "Oluwaseun", "Ingrid", "Raúl", "Thảo", "Zainab", "Liam",
         "Olivia", "Noah", "Emma", "Mateo", "Sofía", "Ji-woo", "Aleksandr", "Anaïs", "Jürgen"]
LAST = ["Smith", "García", "Müller", "Nguyen", "O'Brien", "van der Berg", "Smith-Jones", "Kowalski",
        "Ivanov", "Rossi", "Dubois", "Papadopoulos", "Yılmaz", "Kim", "Tanaka", "Okafor", "Silva",
        "Johansson", "de la Cruz", "McDonald", "Al-Hassan", "Østergaard", "Nakamura", "Hernández",
        "Ó Súilleabháin", "Zhang", "Patel", "Cohen", "Bianchi", "Fernández López"]
NATIVE_NAMES = ["张伟", "王芳", "佐藤 健", "鈴木 花子", "김민준", "이서연", "محمد أحمد", "فاطمة الزهراء",
                "דוד כהן", "שרה לוי", "Иван Петров", "Ελένη Παπαδοπούλου", "राहुल शर्मा", "สมชาย ใจดี",
                "Nguyễn Văn An", "Ahmet Yılmaz", "Søren Kierkegaard", "Łucja Wójcik", "Ἀριστοτέλης"]
CITIES = ["New York", "São Paulo", "Zürich", "Kraków", "München", "Москва", "東京", "北京市", "서울",
          "القاهرة", "Tel Aviv-Yafo", "Reykjavík", "Ciudad de México", "Montréal", "Chicago", "Lagos",
          "Mumbai", "Ho Chi Minh City", "Llanfairpwllgwyngyll", "St. John's", "Coeur d'Alene", "Malmö"]
COUNTRIES2 = ["US", "GB", "DE", "FR", "JP", "CN", "IN", "BR", "MX", "CA", "AU", "NG", "ZA", "KR", "ES",
              "IT", "NL", "SE", "CH", "AR", "EG", "TR", "VN", "PL", "IL"]
COUNTRIES3 = ["USA", "GBR", "DEU", "FRA", "JPN", "CHN", "IND", "BRA", "MEX", "CAN", "AUS", "NGA"]
COUNTRY_NAMES = ["United States", "United Kingdom", "Germany", "Deutschland", "France", "Japan", "日本",
                 "Côte d'Ivoire", "Bosnia and Herzegovina", "Democratic Republic of the Congo", "Türkiye",
                 "Viet Nam", "México", "España", "Россия", "中国", "Saint Vincent and the Grenadines"]
US_STATES = ["AL", "AK", "AZ", "CA", "CO", "CT", "FL", "GA", "IL", "NY", "TX", "WA", "OR", "MA", "PA"]
CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CNY", "INR", "BRL", "MXN", "CHF", "BTC", "ETH", "USDT"]
LOCALES = ["en", "en-US", "en_GB", "fr-CA", "zh-Hans-CN", "zh_TW", "pt-BR", "es-419", "sr-Latn-RS",
           "ar-EG", "he", "ja-JP", "de-CH-1996", "x-klingon", "und"]
TLDS = ["com", "org", "net", "io", "co.uk", "de", "jp", "dev", "ai", "xn--p1ai", "museum", "gov"]
WORDS = ("the of and to in is was for on that with as by at from his her an this be are or not "
         "data table column query index value row error user order customer product price total "
         "payment shipping account login session invoice report service request response server "
         "quick brown fox jumps over lazy dog lorem ipsum dolor sit amet consectetur adipiscing "
         "elit sed do eiusmod tempor incididunt ut labore et dolore magna aliqua").split()
STATUSES = ["active", "inactive", "pending", "suspended", "deleted", "archived", "draft", "approved",
            "rejected", "ACTIVE", "Active"]
HTTP_STATUS = ["200", "201", "204", "301", "302", "304", "400", "401", "403", "404", "409", "422",
               "429", "500", "502", "503", "504"]
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
MIME = ["application/json", "text/html; charset=utf-8", "image/png", "application/octet-stream",
        "multipart/form-data; boundary=----WebKitFormBoundary7MA4YWxkTrZu0gW", "text/csv",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "video/mp4"]
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148",
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.6099.43 Mobile Safari/537.36",
    "curl/8.4.0", "python-requests/2.31.0", "Googlebot/2.1 (+http://www.google.com/bot.html)", "PostmanRuntime/7.36.0",
]
EMOJI = ["😀", "👍", "❤️", "🔥", "🎉", "🇺🇸", "🇯🇵", "👨‍👩‍👧‍👦", "👍🏽", "🏳️‍🌈", "🧑🏿‍💻", "😂", "🙏", "✅", "❌", "⭐"]


def s(rng, chars, k):
    return "".join(rng.choice(chars) for _ in range(k))


def dt(rng, start=1990, years=45):
    base = datetime.datetime(start, 1, 1, tzinfo=datetime.timezone.utc)
    return base + datetime.timedelta(seconds=rng.randrange(years * 365 * 86400), microseconds=rng.randrange(10**6))


def words(rng, lo, hi, vocab=WORDS):
    return " ".join(rng.choice(vocab) for _ in range(rng.randint(lo, hi)))


def name(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def email(rng):
    local = rng.choice([
        lambda: f"{rng.choice(FIRST)}.{rng.choice(LAST)}".lower().replace(" ", "").replace("'", ""),
        lambda: f"{s(rng, 'abcdefghijklmnopqrstuvwxyz', rng.randint(3, 10))}{rng.randint(0, 999)}",
        lambda: f"user+{s(rng, 'abcdefghij', 5)}",
        lambda: f"{rng.choice(FIRST)}_{rng.randint(1, 99)}".upper(),
    ])()
    domain = rng.choice(["gmail.com", "yahoo.co.jp", "outlook.com", "example.org", "company.io",
                         "mail.ru", "proton.me", "university.edu", "münchen.de"])
    return f"{local}@{domain}"


def url(rng):
    host = rng.choice(["www.example.com", "shop.example.co.uk", "api.service.io", "cdn.jsdelivr.net",
                       "en.wikipedia.org", "例え.jp", "localhost:8080", "192.168.1.10"])
    path = "/".join(rng.choice(["products", "api", "v1", "v2", "users", str(rng.randint(1, 99999)),
                                "search", "wiki", "Résumé", "a%20b", "index.html", "img"])
                    for _ in range(rng.randint(0, 5)))
    query = ""
    if rng.random() < 0.5:
        params = {rng.choice(["q", "utm_source", "utm_campaign", "page", "ref", "id", "lang", "sort"]):
                  rng.choice(["shoes", "newsletter", "summer_sale_2024", str(rng.randint(1, 50)), "en", "price desc", "ü&=?"])
                  for _ in range(rng.randint(1, 4))}
        query = "?" + urllib.parse.urlencode(params)
    frag = rng.choice(["", "", "#section-2", "#top"])
    return f"{rng.choice(['https', 'https', 'http'])}://{host}/{path}{query}{frag}"


def ipv4(rng):
    return str(ipaddress.IPv4Address(rng.getrandbits(32)))


def ipv6(rng, compressed=True):
    addr = ipaddress.IPv6Address((0x2001_0db8 << 96) | rng.getrandbits(rng.choice([16, 32, 64, 96])))
    return addr.compressed if compressed else addr.exploded


def uuid4(rng):
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def jsonable(rng, depth=0):
    kind = rng.randrange(7 if depth < 3 else 4)
    if kind == 0:
        return rng.randint(-10**6, 10**6)
    if kind == 1:
        return round(rng.uniform(-1e3, 1e3), rng.randint(0, 6))
    if kind == 2:
        return rng.choice([True, False, None])
    if kind == 3:
        return rng.choice([words(rng, 1, 4), name(rng), "", "with \"quotes\" and \\ backslash", "tab\tnew\nline", "ünïcödé ✓"])
    if kind in (4, 5):
        return {rng.choice(["id", "name", "type", "value", "tags", "meta", "createdAt", "user_id", "items"]):
                jsonable(rng, depth + 1) for _ in range(rng.randint(0, 5))}
    return [jsonable(rng, depth + 1) for _ in range(rng.randint(0, 4))]


# ---------------------------------------------------------------------------------------------
# Identifiers and keys. Each function returns one row; `i` is the row index.
# ---------------------------------------------------------------------------------------------

@column
def uuid_v4(rng, i): return uuid4(rng)
@column
def uuid_v4_upper(rng, i): return uuid4(rng).upper()
@column
def uuid_braced(rng, i): return "{" + uuid4(rng) + "}"
@column
def uuid_no_dashes(rng, i): return uuid.UUID(int=rng.getrandbits(128)).hex
@column
def uuid_v7_sorted(rng, i):
    ms = 1_700_000_000_000 + i * 37 + rng.randrange(30)
    return str(uuid.UUID(int=(ms << 80) | (0x7 << 76) | (rng.getrandbits(12) << 64) | (0b10 << 62) | rng.getrandbits(62)))
@column
def uuid_nil_and_max(rng, i): return rng.choice(["00000000-0000-0000-0000-000000000000", "ffffffff-ffff-ffff-ffff-ffffffffffff", uuid4(rng)])
@column
def ulid(rng, i): return s(rng, CROCKFORD[:8], 1) + s(rng, CROCKFORD, 9) + s(rng, CROCKFORD, 16)
@column
def nanoid(rng, i): return s(rng, URL_SAFE, 21)
@column
def ksuid(rng, i): return s(rng, ALNUM, 27)
@column
def snowflake_id(rng, i): return str(((1_600_000_000_000 + i * 1000) << 22) | rng.getrandbits(22))
@column
def autoincrement(rng, i): return str(i + 1)
@column
def autoincrement_padded(rng, i): return f"{i + 1:010d}"
@column
def mongo_objectid(rng, i): return f"{1_700_000_000 + i:08x}" + rng.randbytes(8).hex()
@column
def sha256_hex(rng, i): return hashlib.sha256(rng.randbytes(16)).hexdigest()
@column
def sha1_hex(rng, i): return hashlib.sha1(rng.randbytes(16)).hexdigest()
@column
def md5_hex_upper(rng, i): return hashlib.md5(rng.randbytes(16)).hexdigest().upper()
@column
def git_short_sha(rng, i): return rng.randbytes(4).hex()[:7]
@column
def crc32_hex(rng, i): return f"0x{zlib.crc32(rng.randbytes(8)):08X}"
@column
def bitcoin_address(rng, i): return rng.choice(["1", "3"]) + s(rng, BASE58, rng.randint(25, 33)) if rng.random() < 0.6 else "bc1q" + s(rng, "qpzry9x8gf2tvdw0s3jn54khce6mua7l", 38)
@column
def ethereum_address(rng, i): return "0x" + "".join(c.upper() if rng.random() < 0.5 else c for c in rng.randbytes(20).hex())
@column
def eth_tx_hash(rng, i): return "0x" + rng.randbytes(32).hex()
@column
def base64_token(rng, i): return base64.b64encode(rng.randbytes(rng.choice([16, 24, 32, 33]))).decode()
@column
def base64url_token(rng, i): return base64.urlsafe_b64encode(rng.randbytes(32)).decode().rstrip("=")
@column
def base32_secret(rng, i): return base64.b32encode(rng.randbytes(20)).decode()
@column
def ascii85_blob(rng, i): return base64.a85encode(rng.randbytes(24)).decode()
@column
def jwt(rng, i):
    enc = lambda obj: base64.urlsafe_b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode().rstrip("=")
    claims = {"sub": str(rng.randint(1, 10**6)), "iat": 1_700_000_000 + i, "role": rng.choice(["admin", "user"]), "name": name(rng)}
    return f"{enc({'alg': 'HS256', 'typ': 'JWT'})}.{enc(claims)}.{base64.urlsafe_b64encode(rng.randbytes(32)).decode().rstrip('=')}"
@column
def api_key(rng, i): return rng.choice(["sk_live_", "sk_test_", "pk_live_", "ghp_", "xoxb-", "AKIA", "AIza", "glpat-"]) + s(rng, ALNUM, rng.randint(16, 40))
@column
def stripe_style_id(rng, i): return rng.choice(["cus_", "pi_", "ch_", "sub_", "in_", "price_", "prod_"]) + s(rng, ALNUM, 14)
@column
def aws_arn(rng, i):
    svc = rng.choice(["s3", "iam", "lambda", "dynamodb", "ec2", "sqs"])
    return f"arn:aws:{svc}:{rng.choice(['us-east-1', 'eu-west-2', 'ap-southeast-1', ''])}:{rng.randint(10**11, 10**12 - 1)}:{rng.choice(['role/', 'function:', 'table/', 'instance/i-'])}{s(rng, HEX, 17)}"
@column
def k8s_pod_name(rng, i): return f"{rng.choice(['frontend', 'api-gateway', 'payment-worker', 'redis'])}-{s(rng, 'bcdfghjklmnpqrstvwxz2456789', 10)}-{s(rng, 'bcdfghjklmnpqrstvwxz2456789', 5)}"
@column
def docker_image(rng, i): return f"{rng.choice(['docker.io/library/', 'ghcr.io/org/', 'registry.example.com:5000/team/', ''])}{rng.choice(['nginx', 'postgres', 'app'])}:{rng.choice(['latest', '1.25.3-alpine', 'v2.1.0', 'sha-' + s(rng, HEX, 7)])}"
@column
def docker_digest(rng, i): return "sha256:" + rng.randbytes(32).hex()
@column
def semver(rng, i): return f"{rng.randint(0, 3)}.{rng.randint(0, 30)}.{rng.randint(0, 99)}" + rng.choice(["", "", "-rc.1", "-beta.2+build.567", "-SNAPSHOT"])
@column
def order_number(rng, i): return f"ORD-{rng.randint(2019, 2025)}-{i:06d}"
@column
def sku(rng, i): return f"{rng.choice(['TSH', 'JKT', 'SHO', 'HAT'])}-{rng.choice(['BLU', 'RED', 'BLK', 'WHT'])}-{rng.choice(['XS', 'S', 'M', 'L', 'XL', 'XXL'])}-{rng.randint(1, 9999):04d}"
@column
def isbn(rng, i):
    body = "978" + s(rng, DIGITS, 9)
    check = (10 - sum(int(c) * (3 if k % 2 else 1) for k, c in enumerate(body)) % 10) % 10
    return rng.choice([f"{body}{check}", f"978-{body[3]}-{body[4:8]}-{body[8:]}-{check}", s(rng, DIGITS, 9) + rng.choice("0123456789X")])
@column
def ean_upc(rng, i): return s(rng, DIGITS, rng.choice([8, 12, 13, 14]))
@column
def vin(rng, i): return s(rng, "ABCDEFGHJKLMNPRSTUVWXYZ0123456789", 17)
@column
def iban(rng, i):
    raw = rng.choice(["DE", "GB", "FR", "NL"]) + s(rng, DIGITS, 2) + s(rng, UPPER_ALNUM, rng.randint(14, 26))
    return raw if rng.random() < 0.5 else " ".join(raw[k:k + 4] for k in range(0, len(raw), 4))
@column
def bic_swift(rng, i): return s(rng, "ABCDEFGHIJKLMNOPQRSTUVWXYZ", 6) + s(rng, UPPER_ALNUM, rng.choice([2, 5]))
@column
def card_number_masked(rng, i): return rng.choice(["**** **** **** ", "XXXX-XXXX-XXXX-", "•••• "]) + s(rng, DIGITS, 4)
@column
def card_test_numbers(rng, i): return rng.choice(["4111111111111111", "4242 4242 4242 4242", "5555555555554444", "378282246310005", "6011-1111-1111-1117"])
@column
def us_ssn_format(rng, i): return f"{rng.randint(0, 899):03d}-{rng.randint(0, 99):02d}-{rng.randint(0, 9999):04d}"
@column
def tax_ids(rng, i): return rng.choice([f"{rng.randint(10, 99)}-{rng.randint(10**6, 10**7 - 1)}", "DE" + s(rng, DIGITS, 9), "GB" + s(rng, DIGITS, 9), s(rng, DIGITS, 11)])
@column
def phone_numbers(rng, i):
    d = s(rng, DIGITS, 10)
    return rng.choice([f"+1{d}", f"({d[:3]}) {d[3:6]}-{d[6:]}", f"{d[:3]}.{d[3:6]}.{d[6:]}", f"+44 20 {d[:4]} {d[4:8]}",
                       f"+81-3-{d[:4]}-{d[4:8]}", f"{d[:3]}-{d[3:6]}-{d[6:]} x{rng.randint(1, 9999)}", f"+91 {d[:5]} {d[5:]}", d])
@column
def phone_e164(rng, i): return "+" + str(rng.choice([1, 44, 49, 81, 86, 91, 234, 55])) + s(rng, DIGITS, rng.randint(8, 11))
@column
def postal_codes(rng, i):
    return rng.choice([s(rng, DIGITS, 5), f"{s(rng, DIGITS, 5)}-{s(rng, DIGITS, 4)}", f"0{s(rng, DIGITS, 4)}",
                       f"{rng.choice(['SW1A', 'EC1A', 'M1', 'B33'])} {rng.randint(1, 9)}{s(rng, 'ABDEFGHJLNPQRSTUWXYZ', 2)}",
                       f"K1A {rng.randint(0, 9)}B{rng.randint(0, 9)}", f"{s(rng, DIGITS, 3)}-{s(rng, DIGITS, 4)}"])
@column
def us_zip(rng, i): return f"{rng.randint(501, 99950):05d}"
@column
def license_plate(rng, i): return rng.choice([f"{s(rng, 'ABCDEFGHJKLMNPRSTUVWXYZ', 3)}-{s(rng, DIGITS, 4)}", f"{s(rng, 'ABCDEFGHJKLMNPRSTUVWXYZ', 2)}{s(rng, DIGITS, 2)} {s(rng, 'ABCDEFGHJKLMNPRSTUVWXYZ', 3)}", f"B-{s(rng, 'ABCDEFGH', 2)} {rng.randint(1, 9999)}"])
@column
def tracking_number(rng, i): return rng.choice(["1Z" + s(rng, UPPER_ALNUM, 16), s(rng, DIGITS, 12), "9400" + s(rng, DIGITS, 18), s(rng, "ABCDEFGHIJKLMNOPQRSTUVWXYZ", 2) + s(rng, DIGITS, 9) + "US"])
@column
def imei(rng, i): return s(rng, DIGITS, 15)
@column
def mac_address(rng, i):
    b = rng.randbytes(6).hex()
    return rng.choice([":".join(b[k:k + 2] for k in range(0, 12, 2)), "-".join(b[k:k + 2] for k in range(0, 12, 2)).upper(), ".".join(b[k:k + 4] for k in range(0, 12, 4)), b])
@column
def ipv4_address(rng, i): return ipv4(rng)
@column
def ipv4_private_sorted(rng, i): return f"10.{i // 65536 % 256}.{i // 256 % 256}.{i % 256}"
@column
def ipv6_compressed(rng, i): return ipv6(rng)
@column
def ipv6_exploded(rng, i): return ipv6(rng, compressed=False)
@column
def ip_mixed_with_ports(rng, i): return rng.choice([f"{ipv4(rng)}:{rng.randint(1, 65535)}", f"[{ipv6(rng)}]:{rng.randint(1, 65535)}", f"{ipv4(rng)}/{rng.randint(8, 32)}", "::1", "127.0.0.1", "0.0.0.0", "::ffff:192.0.2.128"])
@column
def hostname(rng, i): return f"{rng.choice(['web', 'db', 'cache', 'worker'])}-{rng.randint(1, 40):02d}.{rng.choice(['prod', 'staging', 'dev'])}.{rng.choice(['us-east-1', 'eu-central-1'])}.internal.example.com"
@column
def domain_names(rng, i): return rng.choice([f"{s(rng, 'abcdefghijklmnopqrstuvwxyz', rng.randint(3, 15))}.{rng.choice(TLDS)}", "xn--80ak6aa92e.com", "bücher.de", "例え.テスト", "sub.sub2.sub3.example.co.uk"])
@column
def email_addresses(rng, i): return email(rng)
@column
def email_same_domain(rng, i): return f"{rng.choice(FIRST).lower()}.{rng.choice(LAST).lower().replace(' ', '')}{rng.randint(1, 99)}@acme-corp.com"
@column
def urls(rng, i): return url(rng)
@column
def urls_sorted_crawl(rng, i): return f"https://www.example.com/catalog/category-{i // 50:03d}/item-{i:06d}.html"
@column
def url_shared_prefix_varied(rng, i): return f"https://cdn.example.com/assets/{rng.choice(['img', 'js', 'css', 'fonts'])}/{rng.randbytes(8).hex()}.{rng.choice(['png', 'js', 'css', 'woff2'])}"
@column
def file_paths_unix(rng, i): return "/" + "/".join(rng.choice(["home", "usr", "var", "log", "lib", "etc", "opt", "data", "user", "projects", ".cache", "node_modules"]) for _ in range(rng.randint(1, 8))) + rng.choice(["", "/file.txt", "/app.log.1.gz", "/config.yaml", "/.env"])
@column
def file_paths_windows(rng, i): return rng.choice(["C:\\Users\\", "D:\\Data\\", "\\\\fileserver\\share\\", "C:\\Program Files (x86)\\"]) + "\\".join(rng.choice(["Documents", "Report Final (2)", "Résumé", "AppData", "Local", "Temp"]) for _ in range(rng.randint(1, 4))) + rng.choice([".docx", ".xlsx", ".pdf", ".lnk", ""])
@column
def object_store_uris(rng, i): return f"{rng.choice(['s3://', 'gs://', 'abfss://', 'hdfs://namenode:8020/', 'file:///'])}{rng.choice(['data-lake', 'raw-events'])}/year={rng.randint(2020, 2025)}/month={rng.randint(1, 12):02d}/day={rng.randint(1, 28):02d}/part-{rng.randint(0, 99999):05d}-{uuid4(rng)}.c000.snappy.parquet"
@column
def file_names(rng, i): return rng.choice([f"IMG_{dt(rng):%Y%m%d_%H%M%S}.jpg", f"Screenshot {dt(rng):%Y-%m-%d at %H.%M.%S}.png", "Report Final (2) - Copy.docx", f"invoice_{rng.randint(1, 99999)}.pdf", ".gitignore", "archive.tar.gz", "名前.txt", "no_extension", "a" * rng.randint(1, 200) + ".log"])
@column
def git_refs(rng, i): return rng.choice(["refs/heads/main", "refs/heads/feature/", "refs/tags/v", "refs/remotes/origin/", "refs/pull/"]) + rng.choice([f"PROJ-{rng.randint(1, 9999)}-fix-login", f"{rng.randint(1, 3)}.{rng.randint(0, 20)}.0", str(rng.randint(1, 5000)) + "/head", "release/2024.06"])
@column
def jira_keys(rng, i): return f"{rng.choice(['PROJ', 'OPS', 'DATA', 'SEC', 'A'])}-{rng.randint(1, 99999)}"
@column
def redis_keys(rng, i): return f"{rng.choice(['user', 'session', 'cart', 'rate'])}:{rng.randint(1, 10**6)}:{rng.choice(['profile', 'tokens', 'items', 'limit:minute'])}"
@column
def trace_ids(rng, i): return rng.randbytes(16).hex()
@column
def traceparent(rng, i): return f"00-{rng.randbytes(16).hex()}-{rng.randbytes(8).hex()}-{rng.choice(['00', '01'])}"
@column
def metric_names(rng, i): return ".".join(rng.choice(["http", "server", "requests", "duration", "db", "client", "connections", "jvm", "memory", "used", "p99"]) for _ in range(rng.randint(2, 6)))
@column
def prometheus_series(rng, i): return f"http_requests_total{{method=\"{rng.choice(METHODS)}\",status=\"{rng.choice(HTTP_STATUS)}\",path=\"/api/v1/{rng.choice(['users', 'orders'])}\"}}"
@column
def ipfs_cids(rng, i): return rng.choice(["Qm" + s(rng, BASE58, 44), "bafy" + s(rng, "abcdefghijklmnopqrstuvwxyz234567", 55)])
@column
def magnet_links(rng, i): return f"magnet:?xt=urn:btih:{rng.randbytes(20).hex()}&dn={urllib.parse.quote(words(rng, 1, 4))}&tr=udp%3A%2F%2Ftracker.example.org%3A1337"


# ---------------------------------------------------------------------------------------------
# Dates, times, durations
# ---------------------------------------------------------------------------------------------

@column
def iso_date(rng, i): return dt(rng).date().isoformat()
@column
def iso_datetime_z(rng, i): return dt(rng).strftime("%Y-%m-%dT%H:%M:%SZ")
@column
def iso_datetime_micro_offset(rng, i): return dt(rng).astimezone(datetime.timezone(datetime.timedelta(minutes=rng.choice([-300, -360, 0, 330, 545, 600])))).isoformat()
@column
def iso_datetime_nanos(rng, i): return dt(rng).strftime("%Y-%m-%dT%H:%M:%S.") + s(rng, DIGITS, 9) + "Z"
@column
def log_timestamps_sorted(rng, i): return (datetime.datetime(2024, 3, 10, 7, 59, tzinfo=datetime.timezone.utc) + datetime.timedelta(milliseconds=i * 137 + rng.randrange(100))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
@column
def rfc2822_dates(rng, i): return dt(rng).strftime("%a, %d %b %Y %H:%M:%S +0000")
@column
def regional_date_formats(rng, i):
    d = dt(rng)
    return rng.choice([d.strftime("%m/%d/%Y"), d.strftime("%d.%m.%Y"), d.strftime("%d/%m/%y"), d.strftime("%Y%m%d"), d.strftime("%B %d, %Y"),
                       d.strftime("%d-%b-%Y").upper(), f"{d.year}年{d.month}月{d.day}日", f"{d.day} janvier {d.year}", d.strftime("%Y/%m/%d %I:%M %p")])
@column
def unix_epoch(rng, i): return str(rng.randint(0, 2_000_000_000)) if rng.random() < 0.5 else str(rng.randint(10**12, 2 * 10**12))
@column
def times_of_day(rng, i): return rng.choice([f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}", f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d} {rng.choice(['AM', 'PM', 'am', 'p.m.'])}", f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}.{rng.randint(0, 999999):06d}", "24:00", "23:59:60"])
@column
def durations(rng, i): return rng.choice([f"P{rng.randint(0, 30)}DT{rng.randint(0, 23)}H{rng.randint(0, 59)}M", f"{rng.randint(0, 999)}ms", f"{rng.uniform(0, 100):.3f}s", f"{rng.randint(1, 72)} hours", "3 days ago", f"{rng.randint(0, 99):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}", "1h30m", "PT0S"])
@column
def cron_expressions(rng, i): return rng.choice(["*/5 * * * *", "0 0 * * *", "0 9-17 * * MON-FRI", "@hourly", "15 2 1 */3 *", "0 0 12 ? * WED", "@reboot"])
@column
def timezone_names(rng, i): return rng.choice(["America/Chicago", "UTC", "Europe/London", "Asia/Kolkata", "Asia/Kathmandu", "America/Argentina/Buenos_Aires", "Etc/GMT+5", "+05:30", "-08:00", "CST", "Z"])
@column
def year_month_quarter(rng, i): return rng.choice([str(rng.randint(1900, 2100)), f"{rng.randint(2000, 2030)}-Q{rng.randint(1, 4)}", f"FY{rng.randint(20, 30)} Q{rng.randint(1, 4)}", f"{rng.randint(2000, 2030)}-{rng.randint(1, 12):02d}", f"{rng.randint(2000, 2030)}-W{rng.randint(1, 53):02d}"])
@column
def month_and_weekday_names(rng, i): return rng.choice(["January", "Feb", "MARCH", "avril", "Mai", "junio", "Monday", "Tue", "Mittwoch", "木曜日", "Пятница", "sábado"])
@column
def date_ranges(rng, i):
    a = dt(rng).date()
    return f"{a.isoformat()}/{(a + datetime.timedelta(days=rng.randint(0, 400))).isoformat()}"


# ---------------------------------------------------------------------------------------------
# Numbers stored as strings
# ---------------------------------------------------------------------------------------------

@column
def integers(rng, i): return str(rng.randint(-10**rng.randint(1, 9), 10**rng.randint(1, 9)))
@column
def big_integers(rng, i): return str(rng.getrandbits(rng.randint(64, 256)))
@column
def decimals_2dp(rng, i): return f"{rng.uniform(0, 10000):.2f}"
@column
def decimals_varied(rng, i): return rng.choice([f"{rng.uniform(-1e6, 1e6):.{rng.randint(0, 10)}f}", "0", "-0", "0.0", ".5", "5.", "1e-7", "-1.23E+45", "0.1000000000000000055511151231257827"])
@column
def float_specials(rng, i): return rng.choice(["NaN", "nan", "Infinity", "-Infinity", "inf", "-inf", "1.7976931348623157e308", "5e-324", "-0.0", str(rng.random())])
@column
def currency_amounts(rng, i):
    v = rng.uniform(0, 1e6)
    return rng.choice([f"${v:,.2f}", f"{v:,.2f} €".replace(",", "X").replace(".", ",").replace("X", "."), f"£{v:.2f}", f"¥{int(v):,}", f"₹{v:,.2f}", f"-${v:.2f}", f"({v:.2f})", f"USD {v:.2f}", f"{v:.8f} BTC"])
@column
def percentages(rng, i): return rng.choice([f"{rng.uniform(0, 100):.1f}%", f"{rng.randint(0, 100)}%", f"{rng.random():.4f}", f"{rng.uniform(-50, 50):+.2f} %"])
@column
def non_decimal_numbers(rng, i): return rng.choice([hex(rng.getrandbits(32)), bin(rng.getrandbits(12)), oct(rng.getrandbits(16)), f"#{rng.getrandbits(24):06X}", f"{rng.randint(1, 9)}/{rng.randint(2, 16)}", "½", "⅞", "MCMXCIV", "XLII"])
@column
def leading_zero_codes(rng, i): return f"{rng.randint(0, 999):0{rng.choice([4, 6, 8])}d}"
@column
def numerals_other_scripts(rng, i): return rng.choice(["١٢٣٤٥", "۱۲۳", "१२३४", "๑๒๓", "一百二十三", "１２３４５", "壹萬", "Ⅻ", "²³", "٣٫١٤"])
@column
def coordinates(rng, i):
    lat, lon = rng.uniform(-90, 90), rng.uniform(-180, 180)
    return rng.choice([f"{lat:.6f},{lon:.6f}", f"{lat:.4f}, {lon:.4f}", f"POINT({lon:.6f} {lat:.6f})", f"{abs(lat):.0f}°{rng.randint(0, 59)}'{rng.uniform(0, 60):.1f}\"{'N' if lat > 0 else 'S'}",
                       f"SRID=4326;POINT({lon:.5f} {lat:.5f})", json.dumps({"type": "Point", "coordinates": [round(lon, 5), round(lat, 5)]})])
@column
def geohash(rng, i): return s(rng, "0123456789bcdefghjkmnpqrstuvwxyz", rng.randint(5, 12))
@column
def h3_cells(rng, i): return "8" + s(rng, HEX, 1) + s(rng, HEX, 13)
@column
def wkt_polygons(rng, i):
    pts = [(round(rng.uniform(-180, 180), 4), round(rng.uniform(-90, 90), 4)) for _ in range(rng.randint(3, 12))]
    pts.append(pts[0])
    return "POLYGON((" + ", ".join(f"{x} {y}" for x, y in pts) + "))"
@column
def measurements(rng, i): return rng.choice([f"{rng.uniform(0, 200):.1f} kg", f"{rng.randint(4, 7)}'{rng.randint(0, 11)}\"", f"{rng.uniform(-40, 50):.1f}°C", f"{rng.randint(1, 500)} mL", f"{rng.uniform(0, 30):.2f} in", f"{rng.randint(1, 9)}x{rng.randint(1, 9)}x{rng.randint(1, 9)} cm"])
@column
def ratings(rng, i): return rng.choice([f"{rng.randint(1, 10) / 2}", "★" * (k := rng.randint(0, 5)) + "☆" * (5 - k), f"{rng.randint(1, 5)}/5", f"{rng.randint(0, 100)}/100", "A+", "B-", "👍"])


# ---------------------------------------------------------------------------------------------
# Low-cardinality categorical columns
# ---------------------------------------------------------------------------------------------

@column
def booleans_true_false(rng, i): return rng.choice(["true", "false"])
@column
def booleans_every_spelling(rng, i): return rng.choice(["true", "false", "TRUE", "False", "t", "f", "T", "F", "Y", "N", "yes", "no", "1", "0", "on", "off", "✓", "✗"])
@column
def status_enum(rng, i): return rng.choice(STATUSES)
@column
def order_status(rng, i): return rng.choice(["PLACED", "PAID", "SHIPPED", "OUT_FOR_DELIVERY", "DELIVERED", "RETURNED", "REFUNDED", "CANCELLED"])
@column
def single_value_column(rng, i): return "constant"
@column
def two_values_alternating(rng, i): return ["alpha", "beta"][i % 2]
@column
def runs_of_values(rng, i): return ["north", "south", "east", "west"][(i // 64) % 4]
@column
def country_iso2(rng, i): return rng.choice(COUNTRIES2)
@column
def country_iso3(rng, i): return rng.choice(COUNTRIES3)
@column
def country_names(rng, i): return rng.choice(COUNTRY_NAMES)
@column
def us_state_codes(rng, i): return rng.choice(US_STATES)
@column
def currency_codes(rng, i): return rng.choice(CURRENCIES)
@column
def locale_tags(rng, i): return rng.choice(LOCALES)
@column
def gender_values(rng, i): return rng.choice(["M", "F", "male", "female", "Non-binary", "X", "Prefer not to say", "U", "other"])
@column
def color_values(rng, i): return rng.choice([f"#{rng.getrandbits(24):06x}", f"#{rng.getrandbits(12):03X}", f"rgb({rng.randint(0, 255)}, {rng.randint(0, 255)}, {rng.randint(0, 255)})", "red", "Navy Blue", "rgba(0,0,0,0.5)", "hsl(120, 100%, 50%)", "transparent"])
@column
def clothing_sizes(rng, i): return rng.choice(["XS", "S", "M", "L", "XL", "XXL", "3XL", "One Size", "32x34", "10.5", "EU 42", "6-12 months"])
@column
def priorities(rng, i): return rng.choice(["P0", "P1", "P2", "P3", "low", "medium", "high", "critical", "Blocker"])
@column
def log_levels(rng, i): return rng.choice(["TRACE", "DEBUG", "INFO", "INFO", "INFO", "WARN", "WARNING", "ERROR", "FATAL", "CRITICAL"])
@column
def http_methods(rng, i): return rng.choice(METHODS)
@column
def http_status_codes(rng, i): return rng.choice(HTTP_STATUS)
@column
def http_status_lines(rng, i): return rng.choice(["HTTP/1.1 200 OK", "HTTP/2 404", "HTTP/1.0 500 Internal Server Error", "HTTP/1.1 418 I'm a teapot"])
@column
def mime_types(rng, i): return rng.choice(MIME)
@column
def file_extensions(rng, i): return rng.choice([".jpg", ".png", ".pdf", ".tar.gz", ".parquet", "", ".JPG", ".jpeg", ".webp", ".mp4"])
@column
def blood_types(rng, i): return rng.choice(["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"])
@column
def payment_methods(rng, i): return rng.choice(["credit_card", "debit_card", "paypal", "apple_pay", "google_pay", "bank_transfer", "cash", "crypto", "klarna"])
@column
def device_os_browser(rng, i): return rng.choice(["iOS 17.2.1", "Android 14", "Windows 11", "macOS 14.2", "Ubuntu 22.04.3 LTS", "Chrome 120", "Safari 17", "Firefox 121.0", "Edge", "ChromeOS"])
@column
def user_agents(rng, i): return rng.choice(USER_AGENTS)
@column
def airport_codes(rng, i): return rng.choice(["ORD", "LAX", "JFK", "LHR", "NRT", "CDG", "DXB", "KORD", "EGLL", "RJAA"])
@column
def flight_info(rng, i): return rng.choice([f"{rng.choice(['AA', 'UA', 'DL', 'BA', 'LH', 'NH'])}{rng.randint(1, 9999)}", f"{rng.randint(1, 45)}{rng.choice('ABCDEFK')}", f"Gate {rng.choice('ABCDE')}{rng.randint(1, 40)}", s(rng, "ABCDEFGHJKLMNPQRSTUVWXYZ23456789", 6)])
@column
def stock_tickers(rng, i): return rng.choice(["AAPL", "MSFT", "GOOGL", "BRK.A", "BRK-B", "7203.T", "VOD.L", "^GSPC", "EUR/USD", "BTC-USD", "US0378331005", "037833100"])
@column
def industry_codes(rng, i): return rng.choice([str(rng.randint(11, 99)) + s(rng, DIGITS, 4), f"{rng.randint(1000, 9999)}", f"{rng.randint(1000, 9999)}.{rng.randint(10, 99)}.{rng.randint(10, 99)}{rng.randint(10, 99)}"])
@column
def medical_codes(rng, i): return rng.choice([f"{rng.choice('ABCDEFGIJKLMNOR')}{rng.randint(0, 99):02d}.{rng.randint(0, 9)}", f"{rng.randint(10000, 99999)}", f"{rng.randint(10000, 99999)}-{rng.randint(100, 999)}-{rng.randint(10, 99)}", f"{rng.randint(1000, 99999)}-{rng.randint(0, 9)}"])
@column
def emoji_values(rng, i): return rng.choice(EMOJI)
@column
def hashtag_lists(rng, i): return " ".join("#" + rng.choice(["summer", "beach", "foodie", "TBT", "日本", "café", "100DaysOfCode"]) for _ in range(rng.randint(1, 6)))
@column
def category_paths(rng, i): return " > ".join(rng.sample(["Electronics", "Phones", "Smartphones", "Accessories", "Home & Garden", "Kitchen", "Cookware", "Books", "Fiction"], rng.randint(1, 4)))
@column
def enum_case_variants(rng, i): return rng.choice(["Active", "ACTIVE", "active", " active", "active ", "Actve", "ACTIVE\n"])
@column
def feature_flags(rng, i): return rng.choice(["enable_new_checkout", "dark-mode", "beta.search.v2", "FF_PAYMENTS_RETRY", "control", "treatment_a", "treatment_b", "holdout"])
@column
def null_marker_strings(rng, i): return rng.choice(DIRTY)


# ---------------------------------------------------------------------------------------------
# People, places, organizations, free text
# ---------------------------------------------------------------------------------------------

@column
def first_names(rng, i): return rng.choice(FIRST)
@column
def last_names(rng, i): return rng.choice(LAST)
@column
def full_names(rng, i): return rng.choice([name(rng), f"{rng.choice(LAST)}, {rng.choice(FIRST)}", f"Dr. {name(rng)} Jr.", f"{rng.choice(FIRST)} {rng.choice(FIRST)} {rng.choice(LAST)} III", name(rng).upper()])
@column
def native_script_names(rng, i): return rng.choice(NATIVE_NAMES)
@column
def usernames_handles(rng, i): return rng.choice([f"@{s(rng, 'abcdefghijklmnopqrstuvwxyz_0123456789', rng.randint(3, 15))}", f"{rng.choice(FIRST).lower()}{rng.randint(1, 9999)}", "xX_" + s(rng, ALNUM, 6) + "_Xx", f"u/{s(rng, ALNUM, 8)}", f"{rng.choice(FIRST)}#{rng.randint(1000, 9999)}"])
@column
def display_names_with_emoji(rng, i): return f"{rng.choice(FIRST)} {rng.choice(EMOJI)}{rng.choice(['', ' | she/her', ' 🏳️‍🌈', ' (away)', ' 🇧🇷'])}"
@column
def password_hashes(rng, i): return rng.choice([f"$2b$12${s(rng, ALNUM + './', 53)}", f"$argon2id$v=19$m=65536,t=3,p=4${base64.b64encode(rng.randbytes(16)).decode().rstrip('=')}${base64.b64encode(rng.randbytes(32)).decode().rstrip('=')}", f"$6$rounds=5000${s(rng, ALNUM, 16)}${s(rng, ALNUM + './', 86)}", "pbkdf2_sha256$600000$" + s(rng, ALNUM, 22) + "$" + base64.b64encode(rng.randbytes(32)).decode()])
@column
def company_names(rng, i): return f"{rng.choice(['Acme', 'Globex', 'Initech', 'Umbrella', 'Stark', 'Wayne', 'Müller & Söhne', 'Tōkyō Denki', 'Société Générale', 'O’Reilly'])} {rng.choice(['Inc.', 'LLC', 'GmbH', 'Ltd', 'S.A.', 'K.K.', 'Corp.', 'plc', 'AG', 'Pty Ltd', '株式会社'])}"
@column
def job_titles(rng, i): return f"{rng.choice(['Senior', 'Staff', 'Principal', 'Junior', 'Lead', 'VP of', 'Head of', ''])} {rng.choice(['Software Engineer', 'Data Scientist', 'Product Manager', 'Accountant', 'Nurse', 'Sales Associate', 'Barista'])}".strip()
@column
def street_addresses(rng, i): return f"{rng.randint(1, 9999)} {rng.choice(['Main', 'Oak', 'Elm', 'Rue de Rivoli', 'Calle Mayor', 'Königstraße', 'Ōdōri'])} {rng.choice(['St', 'Street', 'Ave', 'Blvd.', 'Rd', ''])}{rng.choice(['', ', Apt 4B', ' #200', ', Suite 1200', ' Unit 7'])}"
@column
def multiline_addresses(rng, i): return f"{name(rng)}\n{rng.randint(1, 999)} Main St{rng.choice(['', chr(10) + 'Floor 3'])}\n{rng.choice(CITIES)}, {rng.choice(US_STATES)} {rng.randint(10000, 99999)}\n{rng.choice(COUNTRY_NAMES)}"
@column
def cities(rng, i): return rng.choice(CITIES)
@column
def product_names(rng, i): return f"{rng.choice(['Ultra', 'Pro', 'Max', 'Mini', 'Classic', 'Eco'])} {rng.choice(['Wireless Headphones', 'Running Shoe', 'Coffee Maker', 'Yoga Mat', '4K Monitor 27\"'])} {rng.choice(['', '- Black', '(2024 Edition)', '™', ' — 2-Pack'])}".strip()
@column
def product_descriptions(rng, i): return words(rng, 15, 80) + rng.choice([".", "!", " ✨", " <b>Free shipping!</b>", ""])
@column
def customer_reviews(rng, i): return rng.choice(["Great product!!! 😍😍", "Terrible. Broke after 2 days 👎", "it's ok i guess", "Exactamente lo que necesitaba", "Sehr gut, schnelle Lieferung.", "非常好！", "5 stars ⭐⭐⭐⭐⭐ would buy again", ""]) + " " + words(rng, 0, 40)
@column
def tweets_and_chat(rng, i): return rng.choice(["lol", "brb", "omg 😂😂😂", f"@{s(rng, ALNUM, 8)} check this out {url(rng)}", "ok", "👍", words(rng, 1, 30), "RT " + words(rng, 3, 20) + " #news"])
@column
def email_subjects(rng, i): return rng.choice(["Re: ", "Fwd: ", "RE: RE: FW: ", "[EXTERNAL] ", "", "Automatic reply: "]) + rng.choice(["Your order has shipped", "Invoice #" + str(rng.randint(1000, 99999)), "Meeting tomorrow?", "🎉 You're invited!", "Passwort zurücksetzen"])
@column
def email_bodies(rng, i): return f"Hi {rng.choice(FIRST)},\r\n\r\n{words(rng, 20, 120)}.\r\n\r\nThanks,\r\n{name(rng)}\r\n--\r\nSent from my iPhone"
@column
def lorem_ipsum(rng, i): return words(rng, 5, 200)
@column
def search_queries(rng, i): return rng.choice(["how to " + words(rng, 2, 6), "pizza near me", "weather", "\"exact phrase\" -exclude site:example.com", "python list comprehension", "天気 東京", "café", ""])
@column
def recipe_lines(rng, i): return rng.choice(["1 ½ cups all-purpose flour", "2 tbsp. olive oil", "¼ tsp salt", "3–4 cloves garlic, minced", "Salt & pepper, to taste", "200 g Zucker"])
@column
def multilingual_text(rng, i): return rng.choice(["The quick brown fox jumps over the lazy dog", "Portez ce vieux whisky au juge blond qui fume", "Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich", "Съешь же ещё этих мягких французских булок", "いろはにほへと ちりぬるを", "我能吞下玻璃而不伤身体。", "다람쥐 헌 쳇바퀴에 타고파", "نص حكيم له سر قاطع وذو شأن عظيم", "דג סקרן שט בים מאוכזב", "Τάχιστη αλώπηξ βαφής ψημένη γη", "ऋषियों को सताने वाले दुष्ट राक्षसों", "เป็นมนุษย์สุดประเสริฐเลิศคุณค่า", "Hello مرحبا 123 שלום world"])
@column
def legal_boilerplate(rng, i): return "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY" + rng.choice(["", ", FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.", "."])
@column
def notes_with_whitespace(rng, i): return rng.choice(["  leading spaces", "trailing spaces   ", "\ttabbed\tvalues\t", "line1\nline2\nline3", "windows\r\nline endings\r\n", "   ", "\n", "non\u00a0breaking\u00a0space", "ideographic\u3000space", "mixed \t \n \r whitespace"])


# ---------------------------------------------------------------------------------------------
# Structured documents and code in a string column
# ---------------------------------------------------------------------------------------------

@column
def json_small_objects(rng, i): return json.dumps({"id": i, "status": rng.choice(STATUSES), "score": round(rng.random(), 3)})
@column
def json_nested(rng, i): return json.dumps(jsonable(rng), ensure_ascii=rng.random() < 0.5)
@column
def json_pretty_printed(rng, i): return json.dumps(jsonable(rng), indent=rng.choice([2, 4, "\t"]))
@column
def json_log_lines(rng, i): return json.dumps({"ts": dt(rng).isoformat(), "level": rng.choice(["info", "warn", "error"]), "msg": words(rng, 3, 12), "trace_id": rng.randbytes(16).hex(), "latency_ms": rng.randint(1, 5000)}, separators=(",", ":"))
@column
def geojson(rng, i): return json.dumps({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(rng.uniform(-180, 180), 6), round(rng.uniform(-90, 90), 6)]}, "properties": {"name": rng.choice(CITIES)}}, ensure_ascii=False)
@column
def apache_access_log(rng, i): return f'{ipv4(rng)} - {rng.choice(["-", "frank"])} [{dt(rng):%d/%b/%Y:%H:%M:%S +0000}] "{rng.choice(METHODS)} /{rng.choice(["index.html", "api/v1/users?id=" + str(rng.randint(1, 999)), "favicon.ico"])} HTTP/1.1" {rng.choice(HTTP_STATUS)} {rng.randint(0, 99999)} "{url(rng)}" "{rng.choice(USER_AGENTS)}"'
@column
def syslog_lines(rng, i): return f"<{rng.randint(0, 191)}>1 {dt(rng).isoformat()} {rng.choice(['host1', 'db-02'])} {rng.choice(['sshd', 'kernel', 'cron'])} {rng.randint(100, 99999)} - - {rng.choice(['Accepted publickey for root from ' + ipv4(rng), 'Out of memory: Killed process ' + str(rng.randint(1, 9999)), 'pam_unix(cron:session): session opened'])}"
@column
def stack_traces(rng, i): return rng.choice([
    "Traceback (most recent call last):\n  File \"/app/main.py\", line 42, in <module>\n    main()\n  File \"/app/main.py\", line 10, in main\n    x = 1 / 0\nZeroDivisionError: division by zero",
    "java.lang.NullPointerException: Cannot invoke \"String.length()\" because \"s\" is null\n\tat com.example.Foo.bar(Foo.java:17)\n\tat com.example.Main.main(Main.java:5)",
    "thread 'main' panicked at src/main.rs:2:5:\nindex out of bounds: the len is 3 but the index is 99\nnote: run with `RUST_BACKTRACE=1`",
    "Error: ENOENT: no such file or directory, open '/tmp/x'\n    at Object.openSync (node:fs:601:3)"])
@column
def sql_statements(rng, i): return rng.choice([f"SELECT * FROM users WHERE id = {rng.randint(1, 10**6)};", "INSERT INTO t (a, b) VALUES ('O''Brien', NULL);", "UPDATE orders SET status = 'shipped' WHERE created_at < now() - interval '7 days'", "SELECT \"weird col\", `back`, [bracket] FROM x -- comment", "DROP TABLE students; --", "WITH cte AS (SELECT 1) SELECT * FROM cte"])
@column
def html_snippets(rng, i): return rng.choice(["<p>Hello <b>world</b></p>", "<a href=\"https://example.com/?a=1&amp;b=2\">link</a>", "<script>alert('xss')</script>", "<div class=\"card\" data-id=\"" + str(i) + "\">" + words(rng, 2, 20) + "</div>", "&lt;escaped&gt; &amp; &quot;entities&quot; &#x1F600;", "<!-- comment --><br/>", "<img src=x onerror=alert(1)>"])
@column
def xml_snippets(rng, i): return f'<?xml version="1.0" encoding="UTF-8"?><order id="{i}"><item sku="{s(rng, UPPER_ALNUM, 8)}" qty="{rng.randint(1, 9)}"/><note><![CDATA[{words(rng, 1, 8)} & <stuff>]]></note></order>'
@column
def csv_and_tsv_lines(rng, i): return rng.choice([f'{i},"{name(rng)}",{rng.uniform(0, 100):.2f},"has, comma","has ""quotes"""', f"{i}\t{rng.choice(STATUSES)}\t{dt(rng).date()}", "a;b;c;;", '"multi\nline",field'])
@column
def yaml_and_toml(rng, i): return rng.choice(["key: value\nlist:\n  - a\n  - b\n", "[server]\nport = 8080\nhost = \"0.0.0.0\"\n", "---\nname: test\nenabled: yes\n...", "a=1\nb=two\n# comment"])
@column
def env_and_connection_strings(rng, i): return rng.choice([f"DATABASE_URL=postgres://user:p%40ss@db.example.com:5432/app?sslmode=require", "REDIS_URL=redis://:secret@localhost:6379/0", "Server=tcp:myserver.database.windows.net,1433;Initial Catalog=mydb;User ID=admin;Password=hunter2;", "mongodb+srv://cluster0.abcde.mongodb.net/?retryWrites=true&w=majority", "jdbc:mysql://localhost:3306/db?useSSL=false", "KEY=value with spaces", "EMPTY="])
@column
def k8s_labels(rng, i): return rng.choice(["app.kubernetes.io/name=frontend", "app.kubernetes.io/version=1.2.3", "tier=backend", "environment=production", "team=data-platform", "kubernetes.io/os=linux"])
@column
def markdown_text(rng, i): return rng.choice(["# Title\n\nSome **bold** and _italic_ text.", "- [ ] todo\n- [x] done", "```rust\nfn main() {}\n```", "[link](https://example.com) and ![img](a.png)", "| a | b |\n|---|---|\n| 1 | 2 |", "> quote\n>> nested"])
@column
def code_snippets(rng, i): return rng.choice(["def f(x):\n    return x * 2\n", "const f = (x) => x ?? 0;", "fn main() { println!(\"{}\", 1); }", "SELECT 1;", "#include <stdio.h>\nint main(void){return 0;}", "for i in range(10): print(i)", "lambda x: x"])
@column
def regex_glob_selectors(rng, i): return rng.choice([r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$", "**/*.rs", "src/{a,b}/*.ts", "$.store.book[?(@.price < 10)].title", "//div[@class='x']/a", "div > p:nth-child(2n+1)::before", r"\d{3}-\d{4}"])
@column
def pem_and_ssh_keys(rng, i): return rng.choice([
    "-----BEGIN CERTIFICATE-----\n" + "\n".join(base64.b64encode(rng.randbytes(48)).decode() for _ in range(rng.randint(3, 12))) + "\n-----END CERTIFICATE-----\n",
    "ssh-ed25519 " + base64.b64encode(rng.randbytes(51)).decode() + f" {rng.choice(FIRST).lower()}@laptop",
    "ssh-rsa " + base64.b64encode(rng.randbytes(279)).decode() + " deploy-key"])
@column
def data_uris(rng, i): return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + rng.randbytes(rng.randint(10, 200))).decode()
@column
def url_encoded_and_escaped(rng, i): return rng.choice([urllib.parse.quote(words(rng, 1, 6) + " &?=/ü"), urllib.parse.quote(urllib.parse.quote("a b&c")), json.dumps("line\nbreak \"quoted\" \\ tab\t"), "C:\\\\path\\\\to\\\\file", "\\u00e9\\u4e2d", "%E2%9C%93", "a+b%2Bc"])
@column
def healthcare_hl7_and_edi(rng, i): return rng.choice([f"MSH|^~\\&|LAB|HOSP|EHR|CLINIC|{dt(rng):%Y%m%d%H%M}||ORU^R01|{rng.randint(1, 10**6)}|P|2.5", f"ISA*00*          *00*          *ZZ*SENDER         *ZZ*RECEIVER       *{dt(rng):%y%m%d}*1200*U*00401*{rng.randint(1, 10**8):09d}*0*P*>~", f"8=FIX.4.4\x019=112\x0135=D\x0149=CLIENT\x0156=BROKER\x0134={i}\x0155=AAPL\x0154=1\x0138={rng.randint(1, 1000)}\x0110={rng.randint(0, 255):03d}\x01"])
@column
def qr_vcard_ical_payloads(rng, i): return rng.choice(["WIFI:T:WPA;S:MyNetwork;P:p@ss;word;;", "BEGIN:VCARD\nVERSION:3.0\nFN:" + name(rng) + "\nTEL:+15551234567\nEND:VCARD", "BEGIN:VEVENT\nDTSTART:20240101T090000Z\nSUMMARY:Standup\nEND:VEVENT", "otpauth://totp/Example:alice@example.com?secret=" + base64.b32encode(rng.randbytes(10)).decode() + "&issuer=Example", "geo:41.8781,-87.6298"])
@column
def location_codes(rng, i): return rng.choice(["///filled.count.soap", "849VCWC8+R9", "EN61fv", "16TDM4893638942", "+40.7128-074.0060/"])
@column
def chess_and_music(rng, i): return rng.choice(["1. e4 e5 2. Nf3 Nc6 3. Bb5 a6", "O-O-O", "Qxf7#", "Cmaj7", "F#m7b5", "Bb/D", "X:1\nT:Tune\nK:G\n|:GABc dedB|"])
@column
def bio_sequences(rng, i): return rng.choice([s(rng, "ACGT", rng.randint(10, 300)), s(rng, "ACGU", rng.randint(10, 100)), s(rng, "ACDEFGHIKLMNPQRSTVWY", rng.randint(10, 200)), ">seq" + str(i) + "\n" + s(rng, "ACGTN", 60)])
@column
def chemistry(rng, i): return rng.choice(["H2O", "C6H12O6", "CH3COOH", "Ca(OH)2", "CC(=O)OC1=CC=CC=C1C(=O)O", "C1=CC=CC=C1", "[Na+].[Cl-]", "InChI=1S/CH4/h1H4", "7732-18-5"])


# ---------------------------------------------------------------------------------------------
# Encoding and Unicode edge cases
# ---------------------------------------------------------------------------------------------

@column
def unicode_normalization_pairs(rng, i):
    word = rng.choice(["café", "naïve", "Ångström", "résumé", "Ελληνικά", "한글", "ﬁance"])
    return unicodedata.normalize(rng.choice(["NFC", "NFD", "NFKC", "NFKD"]), word)
@column
def emoji_sequences(rng, i): return "".join(rng.choice(EMOJI) for _ in range(rng.randint(1, 8)))
@column
def invisible_and_bidi_chars(rng, i): return rng.choice(["zero\u200bwidth", "\ufeffBOM prefixed", "rtl \u202eoverride\u202c text", "joiner\u200dnon\u200cjoiner", "soft\u00adhyphen", "\u2028line sep\u2029para sep", "word\u2060joiner", "\u061c arabic mark"])
@column
def combining_marks_zalgo(rng, i): return "".join(c + "".join(chr(rng.randint(0x300, 0x36F)) for _ in range(rng.randint(0, 6))) for c in rng.choice(["zalgo", "text", "hello"]))
@column
def fullwidth_and_compat(rng, i): return rng.choice(["ＡＢＣ１２３", "ｶﾀｶﾅ", "㍿", "™", "Ⅳ", "ﬀ", "①②③", "𝐁𝐨𝐥𝐝", "𝔉𝔯𝔞𝔨𝔱𝔲𝔯"])
@column
def astral_and_special_codepoints(rng, i): return rng.choice(["\U0010ffff", "\U0001f600", "\ue000private", "\ufffd replacement", "\ufffe\uffff", "𓀀𓀁 hieroglyphs", "🀄🃏", "\U00020000 CJK Ext B"])
@column
def control_characters(rng, i): return rng.choice(["nul\x00inside", "\x00", "bell\x07", "esc\x1b[31mred\x1b[0m", "del\x7f", "form\x0cfeed", "vt\x0btab", "".join(chr(c) for c in range(32) if c != 0x1E)])


def _bytes_column(fn):
    """Register a column whose rows are already bytes, such as invalid UTF-8 or binary."""
    COLUMNS[fn.__name__] = fn
    return fn


@_bytes_column
def invalid_utf8(rng, i): return rng.choice([b"\xc0\xaf", b"\xed\xa0\x80surrogate", b"\x80lone continuation", b"truncated \xe2\x82", b"\xff\xfe", b"\xf5\x80\x80\x80", b"ok then \xc3", b"\xe0\x80\xaf overlong"])
@_bytes_column
def legacy_encodings(rng, i):
    text = rng.choice(["café résumé", "Größe", "naïve façade", "“smart quotes” — dash"])
    return rng.choice([text.encode("latin-1", "replace"), text.encode("cp1252", "replace"), "日本語テキスト".encode(rng.choice(["shift_jis", "euc_jp", "iso2022_jp"])), "中文文本".encode(rng.choice(["gbk", "big5"])), "Привет".encode(rng.choice(["koi8_r", "cp1251"])), text.encode("utf-16-le"), text.encode("utf-16"), text.encode("utf-8").decode("latin-1").encode("utf-8")])
@_bytes_column
def binary_blobs(rng, i): return rng.randbytes(rng.choice([1, 8, 16, 32, 100, 500]))
@_bytes_column
def binary_with_headers(rng, i): return rng.choice([b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff\xe0\x00\x10JFIF", b"%PDF-1.7\n", b"PK\x03\x04", b"SQLite format 3\x00", b"\x1f\x8b\x08\x00", b"GIF89a"]) + rng.randbytes(rng.randint(0, 120))
@_bytes_column
def compressed_text(rng, i): return zlib.compress(words(rng, 5, 60).encode(), rng.randint(0, 9))
@_bytes_column
def packed_integers(rng, i): return b"".join(rng.getrandbits(32).to_bytes(4, "little") for _ in range(rng.randint(1, 16)))
@_bytes_column
def protobuf_like(rng, i): return bytes([0x08, rng.randint(0, 127), 0x12, 5]) + b"hello" + bytes([0x1A, 3]) + rng.randbytes(3)
@_bytes_column
def byte_patterns(rng, i): return rng.choice([b"\x00" * rng.randint(1, 100), b"\xff" * rng.randint(1, 100), b"\xaa\x55" * rng.randint(1, 50), bytes(range(256)).replace(b"\x1e", b""), bytes(rng.randrange(256) for _ in range(rng.randint(0, 64)))])
@_bytes_column
def every_single_byte(rng, i): return bytes([i % 256]) if i % 256 != 0x1E else b""
@_bytes_column
def raw_hashes(rng, i): return hashlib.sha256(i.to_bytes(8, "little")).digest()


# ---------------------------------------------------------------------------------------------
# Blockchain and crypto
# ---------------------------------------------------------------------------------------------

BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
BASE32_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
BIP39 = ("abandon ability able about above absent absorb abstract absurd abuse access accident account accuse "
         "achieve acid acoustic acquire across act action actor actress actual adapt add addict address adjust "
         "admit adult advance advice aerobic affair afford afraid again age agent agree ahead aim air airport "
         "aisle alarm album alcohol alert alien all alley allow almost alone alpha already also alter always "
         "amateur amazing among amount amused analyst anchor ancient anger angle angry animal ankle announce "
         "annual another answer antenna antique anxiety any apart zoo zone wrong youth").split()
TOKENS = ["ETH", "WETH", "USDC", "USDT", "DAI", "WBTC", "stETH", "SHIB", "PEPE", "UNI", "LINK", "SOL", "ARB", "OP", "MATIC"]
CHAINS = ["ethereum", "arbitrum-one", "optimism", "base", "polygon-pos", "bsc", "avalanche-c", "solana-mainnet", "bitcoin", "zksync-era"]


def base58(data):
    """Bitcoin-style base58 of `data`, leading zero bytes as '1'."""
    n = int.from_bytes(data, "big")
    out = ""
    while n:
        n, r = divmod(n, 58)
        out = BASE58[r] + out
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + out


def sha256d(data):
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


@column
def bitcoin_txids(rng, i): return sha256d(rng.randbytes(64))[::-1].hex()
@column
def bitcoin_block_hashes(rng, i):
    zeros = rng.randint(8, 20)
    return "0" * zeros + rng.randbytes(32).hex()[zeros:]
@column
def bitcoin_block_heights_sorted(rng, i): return str(800_000 + i)
@column
def bitcoin_block_headers(rng, i): return f"{rng.choice(['20000000', '2fffe000', '00000020'])}{rng.randbytes(32).hex()}{rng.randbytes(32).hex()}{rng.getrandbits(32):08x}{'17034219'}{rng.getrandbits(32):08x}"
@column
def bitcoin_addresses_all_kinds(rng, i): return rng.choice([
    base58(b"\x00" + rng.randbytes(24)), base58(b"\x05" + rng.randbytes(24)), "bc1q" + s(rng, BECH32, 38), "bc1q" + s(rng, BECH32, 58),
    "bc1p" + s(rng, BECH32, 58), "tb1q" + s(rng, BECH32, 38), "bcrt1q" + s(rng, BECH32, 38), "BC1Q" + s(rng, BECH32, 38).upper()])
@column
def bitcoin_scripts_hex(rng, i): return rng.choice([f"76a914{rng.randbytes(20).hex()}88ac", f"a914{rng.randbytes(20).hex()}87", f"0014{rng.randbytes(20).hex()}", f"0020{rng.randbytes(32).hex()}", f"5120{rng.randbytes(32).hex()}", "6a" + rng.randbytes(rng.randint(1, 80)).hex()])
@column
def bitcoin_raw_tx_hex(rng, i): return "02000000" + rng.choice(["", "0001"]) + "01" + rng.randbytes(32).hex() + rng.randbytes(rng.randint(60, 300)).hex() + "00000000"
@column
def bitcoin_extended_keys(rng, i): return rng.choice(["xpub", "xprv", "ypub", "zpub", "tpub"]) + s(rng, BASE58, 107)
@column
def wif_private_keys(rng, i): return rng.choice(["5H", "5J", "5K"]) + s(rng, BASE58, 49) if rng.random() < 0.5 else rng.choice("KL") + s(rng, BASE58, 51)
@column
def bip32_derivation_paths(rng, i): return rng.choice(["m/44'/0'/0'/0/", "m/49'/0'/0'/0/", "m/84'/0'/0'/1/", "m/86'/0'/0'/0/", "m/44'/60'/0'/0/", "m/44h/501h/0h/"]) + str(rng.randint(0, 999))
@column
def bip39_mnemonics(rng, i): return " ".join(rng.choice(BIP39) for _ in range(rng.choice([12, 15, 18, 24])))
@column
def psbt_base64(rng, i): return "cHNidP8BA" + base64.b64encode(rng.randbytes(rng.randint(60, 400))).decode()
@column
def lightning_invoices(rng, i): return f"lnbc{rng.choice(['', '10u', '2500n', '1m', '20m'])}1p{s(rng, BECH32, rng.randint(180, 320))}"
@column
def satoshi_and_btc_amounts(rng, i): return rng.choice([str(rng.randint(0, 21 * 10**14)), f"{rng.randint(0, 2100) + rng.random():.8f}", f"{rng.randint(0, 10**6)} sats", "0.00000546"])
@column
def ethereum_addresses_lowercase(rng, i): return "0x" + rng.randbytes(20).hex()
@column
def ethereum_vanity_addresses(rng, i):
    zeros = rng.randint(0, 8)
    return "0x" + "0" * zeros + rng.randbytes(20).hex()[zeros:]
@column
def ethereum_block_hashes(rng, i): return "0x" + hashlib.sha3_256(i.to_bytes(8, "big")).hexdigest()
@column
def ethereum_block_numbers(rng, i): return rng.choice([str(19_000_000 + i), hex(19_000_000 + i)])
@column
def ethereum_signatures(rng, i): return "0x" + rng.randbytes(64).hex() + rng.choice(["1b", "1c", "00", "01"])
@column
def ethereum_raw_transactions(rng, i): return "0x02f8" + rng.randbytes(rng.randint(100, 400)).hex()
@column
def ethereum_calldata(rng, i):
    word = lambda value: f"{value:064x}"
    return rng.choice([
        "0xa9059cbb" + "0" * 24 + rng.randbytes(20).hex() + word(rng.randint(0, 10**24)),
        "0x095ea7b3" + "0" * 24 + rng.randbytes(20).hex() + "f" * 64,
        "0x23b872dd" + ("0" * 24 + rng.randbytes(20).hex()) * 2 + word(rng.randint(0, 10**20)),
        "0x" + rng.randbytes(4).hex() + rng.randbytes(32 * rng.randint(0, 10)).hex(), "0x"])
@column
def ethereum_event_topics(rng, i): return rng.choice(["0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef", "0x8c5be1e5ebec7d5bd14f71427d1e84f3dd0314c0f7b2291e5b200ac8c7c3b925", "0x" + "0" * 24 + rng.randbytes(20).hex(), "0x" + rng.randbytes(32).hex()])
@column
def ethereum_logs_json(rng, i): return json.dumps({"address": "0x" + rng.randbytes(20).hex(), "topics": ["0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef", "0x" + "0" * 24 + rng.randbytes(20).hex()], "data": "0x" + f"{rng.randint(0, 10**24):064x}", "blockNumber": hex(19_000_000 + i), "transactionHash": "0x" + rng.randbytes(32).hex(), "logIndex": hex(rng.randint(0, 300)), "removed": False})
@column
def wei_and_token_amounts(rng, i): return rng.choice([str(rng.randint(0, 10**27)), f"{rng.randint(0, 10**6)}.{rng.randint(0, 10**18 - 1):018d}", f"{rng.uniform(0, 300):.2f} gwei", "115792089237316195423570985008687907853269984665640564039457584007913129639935", "0", "1"])
@column
def solidity_signatures(rng, i): return rng.choice(["transfer(address,uint256)", "approve(address,uint256)", "transferFrom(address,address,uint256)", "Transfer(address indexed from, address indexed to, uint256 value)", "swapExactTokensForTokens(uint256,uint256,address[],address,uint256)", "multicall(bytes[])"])
@column
def nft_token_ids_and_uris(rng, i): return rng.choice([str(rng.randint(0, 10_000)), str(rng.getrandbits(256)), f"ipfs://Qm{s(rng, BASE58, 44)}/{rng.randint(0, 9999)}.json", f"ar://{s(rng, URL_SAFE, 43)}", f"https://api.example-nft.io/metadata/{rng.randint(0, 9999)}", "data:application/json;base64," + base64.b64encode(json.dumps({"name": f"Token #{i}"}).encode()).decode()])
@column
def chain_ids_and_caip(rng, i): return rng.choice([f"eip155:{rng.choice([1, 10, 137, 8453, 42161])}", f"eip155:1:0x{rng.randbytes(20).hex()}", "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp", "bip122:000000000019d6689c085ae165831e93", rng.choice(CHAINS)])
@column
def token_symbols_and_pairs(rng, i): return rng.choice([rng.choice(TOKENS), f"{rng.choice(TOKENS)}/{rng.choice(TOKENS)}", f"{rng.choice(TOKENS)}-{rng.choice(TOKENS)} {rng.choice(['0.05%', '0.3%', '1%'])}", f"{rng.choice(TOKENS)}USDT"])
@column
def ens_and_named_accounts(rng, i): return rng.choice([f"{s(rng, 'abcdefghijklmnopqrstuvwxyz0123456789', rng.randint(3, 15))}.eth", f"{rng.choice(FIRST).lower()}.near", f"{s(rng, 'abcdefghijklmnopqrstuvwxyz', 6)}.sol", "🦊.eth", "vitalik.eth"])
@column
def solana_addresses(rng, i): return base58(rng.randbytes(32))
@column
def solana_signatures(rng, i): return base58(rng.randbytes(64))
@column
def other_chain_addresses(rng, i): return rng.choice([
    "cosmos1" + s(rng, BECH32, 38), "osmo1" + s(rng, BECH32, 38), "celestia1" + s(rng, BECH32, 38),
    "addr1" + s(rng, BECH32, 98), "stake1" + s(rng, BECH32, 53), "T" + s(rng, BASE58, 33), "r" + s(rng, BASE58, rng.randint(24, 33)),
    "ltc1q" + s(rng, BECH32, 38), "L" + s(rng, BASE58, 33), "D" + s(rng, BASE58, 33), "1" + s(rng, BASE58, 47),
    "tz1" + s(rng, BASE58, 33), s(rng, BASE32_UPPER, 58), "4" + s(rng, BASE58, 94), "G" + s(rng, BASE32_UPPER, 55),
    f"0.0.{rng.randint(1, 10**7)}", "0x" + rng.randbytes(32).hex(), "f1" + s(rng, "abcdefghijklmnopqrstuvwxyz234567", 38),
    "bitcoincash:q" + s(rng, BECH32, 41), "zs1" + s(rng, BECH32, 75)])
@column
def merkle_roots_and_nonces(rng, i): return rng.choice([rng.randbytes(32).hex(), "0x" + rng.randbytes(8).hex(), str(rng.getrandbits(32)), "0x0000000000000000"])
@column
def arweave_tx_ids(rng, i): return s(rng, URL_SAFE, 43)


# ---------------------------------------------------------------------------------------------
# Cloud, infrastructure, security
# ---------------------------------------------------------------------------------------------

@column
def aws_resource_ids(rng, i): return rng.choice(["i-", "ami-", "vpc-", "subnet-", "sg-", "vol-", "eni-", "snap-"]) + rng.randbytes(9).hex()[:17]
@column
def aws_request_ids(rng, i): return rng.choice([uuid4(rng), s(rng, UPPER_ALNUM, 16), s(rng, ALNUM + "+/", 56) + "="])
@column
def s3_etags(rng, i): return rng.choice([f'"{rng.randbytes(16).hex()}"', f'"{rng.randbytes(16).hex()}-{rng.randint(2, 999)}"', rng.randbytes(16).hex()])
@column
def azure_resource_ids(rng, i): return f"/subscriptions/{uuid4(rng)}/resourceGroups/{rng.choice(['rg-prod', 'RG-Dev-001'])}/providers/Microsoft.{rng.choice(['Compute/virtualMachines', 'Storage/storageAccounts', 'Sql/servers'])}/{s(rng, 'abcdefghijklmnopqrstuvwxyz0123456789', 12)}"
@column
def gcp_resource_names(rng, i): return f"projects/{rng.choice(['my-project-123456', 'prod-data'])}/{rng.choice(['locations/us-central1/functions/', 'datasets/', 'topics/', 'zones/us-east1-b/instances/'])}{s(rng, 'abcdefghijklmnopqrstuvwxyz-0123456789', rng.randint(4, 30))}"
@column
def container_ids(rng, i): return rng.choice([rng.randbytes(32).hex(), rng.randbytes(6).hex(), "containerd://" + rng.randbytes(32).hex(), "docker://" + rng.randbytes(32).hex()])
@column
def api_global_ids(rng, i): return rng.choice([f"gid://shopify/{rng.choice(['Product', 'Order', 'Customer'])}/{rng.randint(10**12, 10**13)}", base64.b64encode(f"User:{rng.randint(1, 10**6)}".encode()).decode(), s(rng, ALNUM, 15), s(rng, ALNUM, 18), rng.choice("UCDWT") + s(rng, UPPER_ALNUM, rng.choice([8, 10])), f"{rng.randint(10**17, 10**18)}", f"spotify:track:{s(rng, ALNUM, 22)}", s(rng, URL_SAFE, 11), f"STEAM_0:{rng.randint(0, 1)}:{rng.randint(1, 10**8)}", f"7656119{rng.randint(10**9, 10**10 - 1)}"])
@column
def http_headers(rng, i): return rng.choice([f"Authorization: Bearer {s(rng, URL_SAFE, 40)}", f"Content-Type: {rng.choice(MIME)}", f"Set-Cookie: session={rng.randbytes(16).hex()}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=3600", f"X-Forwarded-For: {ipv4(rng)}, {ipv4(rng)}", f"Accept-Language: {rng.choice(LOCALES)},en;q=0.8", "Cache-Control: no-cache, no-store, must-revalidate", f"ETag: W/\"{rng.randbytes(8).hex()}\""])
@column
def cookies(rng, i): return "; ".join(f"{rng.choice(['_ga', '_gid', 'sessionid', 'csrftoken', 'NID', '__cf_bm', 'ajs_anonymous_id'])}={rng.choice([f'GA1.2.{rng.randint(10**8, 10**9)}.{rng.randint(10**9, 2 * 10**9)}', rng.randbytes(16).hex(), uuid4(rng), s(rng, URL_SAFE, 40)])}" for _ in range(rng.randint(1, 6)))
@column
def cve_cwe_cvss(rng, i): return rng.choice([f"CVE-{rng.randint(1999, 2026)}-{rng.randint(1, 99999):04d}", f"CWE-{rng.randint(1, 1400)}", f"CVSS:3.1/AV:{rng.choice('NALP')}/AC:{rng.choice('LH')}/PR:{rng.choice('NLH')}/UI:{rng.choice('NR')}/S:{rng.choice('UC')}/C:{rng.choice('NLH')}/I:{rng.choice('NLH')}/A:{rng.choice('NLH')}", f"GHSA-{s(rng, '23456789cfghjmpqrvwx', 4)}-{s(rng, '23456789cfghjmpqrvwx', 4)}-{s(rng, '23456789cfghjmpqrvwx', 4)}"])
@column
def tls_fingerprints(rng, i): return rng.choice([":".join(f"{b:02X}" for b in rng.randbytes(20)), ":".join(f"{b:02x}" for b in rng.randbytes(32)), rng.randbytes(16).hex(), f"t13d{rng.randint(1000, 1999)}h2_{rng.randbytes(6).hex()}_{rng.randbytes(6).hex()}"])
@column
def oauth_scopes_and_sri(rng, i): return rng.choice([" ".join(rng.sample(["openid", "profile", "email", "read:user", "repo", "offline_access", "https://www.googleapis.com/auth/drive.readonly"], rng.randint(1, 4))), "sha384-" + base64.b64encode(rng.randbytes(48)).decode(), "sha256-" + base64.b64encode(rng.randbytes(32)).decode()])
@column
def package_identifiers(rng, i): return rng.choice([f"pkg:npm/{rng.choice(['lodash', '@babel/core', 'react'])}@{rng.randint(1, 20)}.{rng.randint(0, 30)}.{rng.randint(0, 30)}", f"numpy=={rng.randint(1, 2)}.{rng.randint(0, 30)}.{rng.randint(0, 9)}", f"org.apache.arrow:arrow-vector:{rng.randint(10, 18)}.0.0", "^1.2.3", "~>2.0", ">=3.8,<4", f"cpe:2.3:a:{rng.choice(['apache', 'openssl'])}:{rng.choice(['log4j', 'openssl'])}:{rng.randint(1, 3)}.{rng.randint(0, 20)}:*:*:*:*:*:*:*", "Apache-2.0 OR MIT", "GPL-3.0-only WITH Classpath-exception-2.0"])
@column
def mqtt_topics_and_iot(rng, i): return rng.choice([f"home/{rng.choice(['livingroom', 'kitchen', 'garage'])}/{rng.choice(['temperature', 'humidity', 'motion'])}", f"devices/{s(rng, UPPER_ALNUM, 12)}/telemetry", f"$aws/things/{s(rng, ALNUM, 10)}/shadow/update", f"fw-{rng.randint(1, 9)}.{rng.randint(0, 99)}.{rng.randint(0, 999)}-{s(rng, HEX, 7)}", f"SN{rng.randint(10**9, 10**10)}"])
@column
def telecom_ids(rng, i): return rng.choice([s(rng, DIGITS, rng.choice([19, 20])), "310" + s(rng, DIGITS, 12), "1" + s(rng, DIGITS, 10), rng.choice(["internet", "fast.t-mobile.com", "vzwinternet"])])


# ---------------------------------------------------------------------------------------------
# Government, finance, science, logistics, commerce identifiers
# ---------------------------------------------------------------------------------------------

@column
def national_ids(rng, i): return rng.choice([f"{s(rng, DIGITS, 3)}.{s(rng, DIGITS, 3)}.{s(rng, DIGITS, 3)}-{s(rng, DIGITS, 2)}", s(rng, DIGITS, 17) + rng.choice(DIGITS + "X"), f"{s(rng, DIGITS, 4)} {s(rng, DIGITS, 4)} {s(rng, DIGITS, 4)}", f"{s(rng, DIGITS, 3)} {s(rng, DIGITS, 3)} {s(rng, DIGITS, 4)}", s(rng, "ABCDEFGHJKLMNPRSTUVWXYZ", 2) + s(rng, DIGITS, 6) + rng.choice("ABCD"), rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") + s(rng, DIGITS, 8)])
@column
def bank_routing_and_accounts(rng, i): return rng.choice([s(rng, DIGITS, 9), s(rng, DIGITS, rng.randint(6, 17)), f"{rng.randint(10, 99)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}", s(rng, UPPER_ALNUM, 18) + s(rng, DIGITS, 2), f"{rng.randint(1, 12):02d}/{rng.randint(25, 35)}"])
@column
def securities_ids(rng, i): return rng.choice(["US" + s(rng, UPPER_ALNUM, 9) + rng.choice(DIGITS), s(rng, UPPER_ALNUM, 9), s(rng, UPPER_ALNUM, 7), f"{rng.choice(['AAPL', 'SPY', 'TSLA']):<6}{rng.randint(24, 27)}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}{rng.choice('CP')}{rng.randint(1, 99999):05d}000", f"{rng.choice(['ES', 'NQ', 'CL', 'GC'])}{rng.choice('FGHJKMNQUVXZ')}{rng.randint(4, 9)}"])
@column
def legal_and_case_numbers(rng, i): return rng.choice([f"{rng.randint(1, 9)}:{rng.randint(10, 26)}-{rng.choice(['cv', 'cr', 'bk'])}-{rng.randint(1, 99999):05d}", f"{rng.randint(2000, 2026)}-CA-{rng.randint(1, 99999):06d}", f"Pub. L. {rng.randint(90, 118)}-{rng.randint(1, 400)}", f"{rng.randint(1, 600)} U.S. {rng.randint(1, 999)} ({rng.randint(1800, 2025)})"])
@column
def government_geo_codes(rng, i): return rng.choice([f"{rng.randint(1, 56):02d}{rng.randint(1, 999):03d}", f"{rng.randint(1, 56):02d}{rng.randint(1, 999):03d}{rng.randint(1, 999999):06d}", f"{rng.randint(100, 999)}-{rng.randint(100, 999)}-{rng.randint(10, 99)}", s(rng, DIGITS, 10)])
@column
def science_identifiers(rng, i): return rng.choice([f"10.{rng.randint(1000, 99999)}/{s(rng, 'abcdefghijklmnopqrstuvwxyz0123456789.-', rng.randint(5, 25))}", f"0000-000{rng.randint(1, 3)}-{rng.randint(1000, 9999)}-{rng.randint(100, 999)}{rng.choice(DIGITS + 'X')}", f"{rng.randint(7, 26):02d}{rng.randint(1, 12):02d}.{rng.randint(1, 30000):05d}v{rng.randint(1, 5)}", f"PMID:{rng.randint(1, 40_000_000)}", f"rs{rng.randint(1, 10**9)}", f"NM_{rng.randint(1, 999999):06d}.{rng.randint(1, 9)}:c.{rng.randint(1, 5000)}{rng.choice('ACGT')}>{rng.choice('ACGT')}", rng.choice(["BRCA1", "TP53", "EGFR", "HLA-DRB1*15:01"]), f"NC_{rng.randint(1, 24):06d}.{rng.randint(9, 12)}"])
@column
def logistics_codes(rng, i): return rng.choice([s(rng, "ABCDEFGHIJKLMNOPQRSTUVWXYZ", 3) + "U" + s(rng, DIGITS, 7), f"{rng.randint(1000, 9999)}.{rng.randint(10, 99)}.{rng.randint(1000, 9999)}", f"{rng.randint(100, 999)}-{s(rng, DIGITS, 8)}", "00" + s(rng, DIGITS, 18), f"(01){s(rng, DIGITS, 14)}(17){rng.randint(24, 30)}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}(10)LOT{rng.randint(1, 9999)}", f"IMO {rng.randint(1000000, 9999999)}"])
@column
def commerce_codes(rng, i): return rng.choice([f"{rng.choice(['SUMMER', 'WELCOME', 'BF'])}{rng.randint(10, 99)}-{s(rng, UPPER_ALNUM, 4)}", "-".join(s(rng, UPPER_ALNUM, 4) for _ in range(4)), f"cart_{uuid4(rng)}", f"POL-{rng.randint(10**6, 10**7)}", f"CLM{rng.randint(10**8, 10**9)}", f"{rng.choice(['CS', 'MATH', 'BIO'])} {rng.randint(100, 499)}", rng.choice(["A", "A-", "B+", "C", "F", "P", "W", "INC"])])
@column
def email_message_ids_and_mime(rng, i): return rng.choice([f"<{uuid4(rng)}@mail.example.com>", f"<CA+{s(rng, URL_SAFE, 40)}@mail.gmail.com>", "=?UTF-8?B?" + base64.b64encode("Résumé für Sie ✓".encode()).decode() + "?=", "=?ISO-8859-1?Q?Caf=E9?=", "Caf=C3=A9 au lait=\r\n continued", f"Received: from {ipv4(rng)} by mx.example.com; {dt(rng):%a, %d %b %Y %H:%M:%S +0000}"])


# ---------------------------------------------------------------------------------------------
# More writing systems and text forms
# ---------------------------------------------------------------------------------------------

@column
def more_scripts(rng, i): return rng.choice(["Բարեւ աշխարհ", "გამარჯობა მსოფლიო", "ሰላም ልዑል", "வணக்கம் உலகம்", "ওহে বিশ্ব", "សួស្តី​ពិភពលោក", "မင်္ဂလာပါ ကမ္ဘာ", "བཀྲ་ཤིས་བདེ་ལེགས།", "ᠮᠣᠩᠭᠣᠯ", "ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ", "ᐊᐃᓐᓇᐅᔭᖅ", "ආයුබෝවන්", "ສະບາຍດີ", "ہیلو دنیا", "سلام دنیا", "װעלט", "Xin chào thế giới", "Hawaiʻi ʻŌlelo", "Diné bizaad", "ꦲꦤꦕꦫꦏ", "𐌷𐌰𐌹𐌻𐍃"])
@column
def emoticons_and_ascii_art(rng, i): return rng.choice([":-)", ";)", ":'(", "¯\\_(ツ)_/¯", "(╯°□°)╯︵ ┻━┻", "( ͡° ͜ʖ ͡°)", "<3", "^_^", "┌─┬─┐\n│a│b│\n└─┴─┘", "  /\\_/\\\n ( o.o )\n  > ^ <", "l33t h4x0r", "****", "f***"])
@column
def math_and_markup(rng, i): return rng.choice(["∫₀^∞ e^{-x²} dx = √π/2", "\\frac{a}{b} + \\sum_{i=1}^{n} i^2", "x² + y² = r²", "E=mc²", "a ≤ b ≠ c ≈ d", "∀x∈ℝ ∃y: y>x", "[b]bold[/b] [url=http://x]x[/url]", "'''bold''' [[Wiki link|text]]", "{{Infobox|name=X}}"])
@column
def morse_braille_and_rot13(rng, i): return rng.choice(["... --- ...", ".... . .-.. .-.. ---", "⠓⠑⠇⠇⠕ ⠺⠕⠗⠇⠙", "Uryyb jbeyq", "01001000 01101001", "0000: 48 65 6c 6c 6f 20 77 6f  Hello wo", "begin 644 file.txt\n#86)C\n`\nend"])
@column
def poetry_and_lyrics(rng, i): return rng.choice(["Two roads diverged in a yellow wood,\nAnd sorry I could not travel both", "古池や\n蛙飛び込む\n水の音", "Shall I compare thee to a summer’s day?\nThou art more lovely and more temperate:", "La la la (la la la)\n[Chorus]\nOh oh oh"])
@column
def short_high_cardinality(rng, i): return s(rng, ALNUM + "_-.", rng.randint(1, 23))
@column
def git_commit_messages(rng, i): return rng.choice(["fix: ", "feat(api)!: ", "chore: ", "Merge branch 'main' into ", "Revert \"", "WIP ", ""]) + words(rng, 2, 10) + rng.choice(["", "\n\nCo-Authored-By: Someone <someone@example.com>", "\n\nCloses #" + str(rng.randint(1, 9999)), "\n\nSigned-off-by: Dev <dev@example.org>"])


# ---------------------------------------------------------------------------------------------
# Length and shape edge cases
# ---------------------------------------------------------------------------------------------

@column
def all_empty(rng, i): return ""
@column
def single_characters(rng, i): return rng.choice("abcdefghijklmnopqrstuvwxyz0123456789 _-.")
@column
def simd_boundary_lengths(rng, i): return "x" * [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129][i % 18]
@column
def increasing_lengths(rng, i): return s(rng, ALNUM, i % 300)
@column
def long_shared_prefix(rng, i): return "https://very-long-shared-prefix.example.com/" + "segment/" * 20 + str(rng.randint(0, 10**9))
@column
def long_shared_suffix(rng, i): return str(rng.randint(0, 10**9)) + "@" + "subdomain." * 15 + "example.com"
@column
def differ_in_last_byte(rng, i): return "a" * 100 + chr(97 + i % 26)
@column
def char_n_space_padded(rng, i): return f"{rng.choice(FIRST):<20}"[:20]
@column
def right_aligned_numbers(rng, i): return f"{rng.randint(0, 99999):>10}"
@column
def very_long_rows(rng, i): return words(rng, 500, 3000) if i % 7 == 0 else words(rng, 1, 5)
@column
def mixed_types(rng, i): return rng.choice([str(rng.randint(0, 999)), uuid4(rng), dt(rng).isoformat(), name(rng), "", "true", f"{rng.random():.5f}", url(rng), json.dumps({"a": i}), rng.choice(EMOJI)])
@column
def mostly_hex_with_outliers(rng, i): return rng.randbytes(8).hex() if rng.random() > 0.04 else rng.choice(DIRTY + ["not-hex!", "ZZZZ"])
@column
def mostly_uuid_with_outliers(rng, i): return uuid4(rng) if rng.random() > 0.03 else rng.choice(DIRTY)
@column
def mostly_digits_with_outliers(rng, i): return s(rng, DIGITS, rng.randint(1, 12)) if rng.random() > 0.05 else rng.choice(["-1", "1,000", "12.5", "N/A", "", "∞"])
@column
def near_duplicates(rng, i): return rng.choice(["Acme Inc.", "ACME Inc", "Acme, Inc.", "acme inc", "Acme Incorporated", "Acme Inc. ", "Ácme Inc."])


# ---------------------------------------------------------------------------------------------

def header(rng):
    head = bytearray(rng.randbytes(HEADER_LEN))
    head[0] |= 1
    return bytes(head)


def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent.parent / "corpus" / "roundtrip")
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for name_, row in COLUMNS.items():
        for variant, (lo, hi) in enumerate(ROW_COUNTS):
            rng = random.Random(f"{name_}:{variant}")
            rows, size = [], 0
            for i in range(rng.randint(lo, hi)):
                value = row(rng, i)
                if variant == 2 and rng.random() < 0.03:
                    value = rng.choice(DIRTY)
                data = value if isinstance(value, bytes) else value.encode("utf-8", "surrogatepass")
                size += len(data) + 1
                if size > MAX_BODY_BYTES and rows:
                    break
                rows.append(data)
            (out / f"{name_}-{variant}").write_bytes(header(rng) + ROW_SEPARATOR.join(rows))
            written += 1
    print(f"wrote {written} seeds for {len(COLUMNS)} columns to {out}")


if __name__ == "__main__":
    main()
