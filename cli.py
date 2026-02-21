"""
CLI for Multi-Model Local RAG with LM Studio

Commands:
  ingest  - Add documents to the knowledge base
  query   - Ask questions against ingested documents
  chat    - Interactive chat mode
  status  - Show system status and loaded models
  clear   - Reset the vector store
"""

import argparse
import sys
import os

# Ensure we can find config.yaml relative to this script
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from rag import LMStudioRAG


def cmd_ingest(args):
    """Ingest documents into the RAG system."""
    rag = LMStudioRAG(args.config)

    print(f"\n🔄 Ingesting from: {args.path}")
    print(f"   Embedding model: {rag.embedding_model}")
    print()

    try:
        stats = rag.ingest(args.path, recursive=not args.no_recursive)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
        print("\n💡 Make sure:")
        print("   1. LM Studio is running with the server enabled")
        print(f"   2. Embedding model '{rag.embedding_model}' is available")
        print("   3. Check config.yaml for correct settings")
        sys.exit(1)

    print(f"\n✅ Ingestion complete:")
    print(f"   Files processed: {stats['files_processed']}")
    print(f"   Chunks added:    {stats['chunks_added']}")
    print(f"   Files skipped:   {stats['files_skipped']}")
    print(f"   Total in store:  {rag.collection.count()}")


def cmd_query(args):
    """Query the RAG system."""
    rag = LMStudioRAG(args.config)
    question = " ".join(args.question)

    print(f"\n❓ Question: {question}")
    print(f"   Embedding model: {rag.embedding_model}")
    print(f"   Chat model:      {rag.chat_model}")
    print()

    try:
        answer = rag.query(question, show_sources=not args.no_sources)
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n💡 Make sure LM Studio is running and models are available.")
        sys.exit(1)

    print(f"\n💬 Answer:\n{answer}")


def cmd_chat(args):
    """Interactive chat mode with RAG."""
    rag = LMStudioRAG(args.config)

    print(f"\n🤖 Interactive RAG Chat")
    print(f"   Embedding: {rag.embedding_model}")
    print(f"   Chat:      {rag.chat_model}")
    print(f"   Documents: {rag.collection.count()} chunks stored")
    print(f"   Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        try:
            answer = rag.query(question)
            print(f"\nAssistant: {answer}\n")
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


def cmd_status(args):
    """Show RAG system status."""
    rag = LMStudioRAG(args.config)
    info = rag.status()

    print("\n📊 RAG System Status")
    print(f"   LM Studio URL:   {info['lmstudio_url']}")
    print(f"   Embedding model:  {info['embedding_model']}")
    print(f"   Chat model:       {info['chat_model']}")
    print(f"   Collection:       {info['collection']}")
    print(f"   Documents stored: {info['documents_stored']} chunks")

    models = info.get("available_models", [])
    if isinstance(models, list):
        print(f"\n   Available models in LM Studio ({len(models)}):")
        for m in models:
            print(f"     - {m}")
    else:
        print(f"\n   ⚠️  {models}")


def cmd_clear(args):
    """Clear the vector store."""
    rag = LMStudioRAG(args.config)

    if not args.yes:
        count = rag.collection.count()
        confirm = input(
            f"⚠️  This will delete {count} chunks. Continue? [y/N] "
        ).strip()
        if confirm.lower() not in ("y", "yes"):
            print("Cancelled.")
            return

    rag.clear()
    print("✅ Vector store cleared.")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Model Local RAG System powered by LM Studio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py ingest ./documents
  python cli.py ingest report.pdf
  python cli.py query "What are the key findings?"
  python cli.py chat
  python cli.py status
  python cli.py clear
        """,
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config file (default: config.yaml)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ingest
    p_ingest = subparsers.add_parser("ingest", help="Add documents to knowledge base")
    p_ingest.add_argument("path", help="File or directory to ingest")
    p_ingest.add_argument(
        "--no-recursive",
        action="store_true",
        help="Don't recurse into subdirectories",
    )
    p_ingest.set_defaults(func=cmd_ingest)

    # query
    p_query = subparsers.add_parser("query", help="Ask a question")
    p_query.add_argument("question", nargs="+", help="Your question")
    p_query.add_argument(
        "--no-sources", action="store_true", help="Don't show source files"
    )
    p_query.set_defaults(func=cmd_query)

    # chat
    p_chat = subparsers.add_parser("chat", help="Interactive chat mode")
    p_chat.set_defaults(func=cmd_chat)

    # status
    p_status = subparsers.add_parser("status", help="Show system status")
    p_status.set_defaults(func=cmd_status)

    # clear
    p_clear = subparsers.add_parser("clear", help="Clear the vector store")
    p_clear.add_argument(
        "-y", "--yes", action="store_true", help="Skip confirmation prompt"
    )
    p_clear.set_defaults(func=cmd_clear)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
