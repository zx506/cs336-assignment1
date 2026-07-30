s = "hello! 你好"

for encoding in ["utf-8", "utf-16", "utf-32"]:
    encoded = s.encode(encoding)
    print(encoding, encoded, len(encoded), list(encoded))