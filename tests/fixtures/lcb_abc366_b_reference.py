def main():
    n = int(input())
    rows = [input().rstrip("\n") for _ in range(n)]
    width = max(map(len, rows))
    for column in range(width):
        rotated = "".join(
            rows[index][column] if column < len(rows[index]) else "*"
            for index in range(n - 1, -1, -1)
        )
        print(rotated.rstrip("*"))


if __name__ == "__main__":
    main()
