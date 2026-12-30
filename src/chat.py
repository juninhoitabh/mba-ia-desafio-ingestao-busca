from search import search_prompt

def main():
    try:
        chain = search_prompt()

        if not chain:
            print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
            return

        print("Faça sua pergunta (ou digite 'sair' para encerrar):")
        while True:
            question = input("\nPERGUNTA: ").strip()
            if question.lower() == "sair":
                break
            if question:
                print(f"RESPOSTA: {chain.invoke(question)}")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
