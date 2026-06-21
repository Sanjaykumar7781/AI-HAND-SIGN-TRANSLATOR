from src.translation.word_builder import WordBuilder

wb = WordBuilder()

for _ in range(15):
    print(wb.update("H"))

for _ in range(15):
    print(wb.update("E"))

for _ in range(15):
    print(wb.update("L"))

for _ in range(15):
    print(wb.update("L"))

for _ in range(15):
    print(wb.update("O"))