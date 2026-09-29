defmodule Atelier.Runtime.LangChain.ChainTest do
  @moduledoc """
  What is this framework's rather than the library's.

  The contract every adapter satisfies is `Atelier.Test.RuntimeConformance`,
  which this package also runs. These are the things only a chain has: the way a
  turn repeats while a tool is outstanding, what a turn cap does, what happens
  when the model refuses, and the one thing this framework does not have at all.
  """

  use Atelier.Test.DataCase, async: false

  alias Atelier.Definition
  alias Atelier.Runtime.LangChain
  alias Atelier.Runtime.LangChain.TestModel
  alias Atelier.Test.Seed

  setup do
    Seed.seed()
    System.put_env("ATELIER_TEST_GROK_KEY", "chain-test")
    on_exit(fn -> System.delete_env("ATELIER_TEST_GROK_KEY") end)
    :ok
  end

  defp definition(attrs \\ %{}) do
    Definition.new!(
      Map.merge(
        %{
          agent_key: "chain",
          system_prompt: "Answer briefly.",
          model: %{"provider" => "grok", "model" => "grok-3"}
        },
        attrs
      )
    )
  end

  defp input(text \\ "hello"),
    do: %{"messages" => [%{"role" => "user", "content" => text}]}

  describe "the chain" do
    test "a turn that calls a tool runs again, and both turns are recorded" do
      {:ok, execution} =
        LangChain.run(definition(%{tools: ["code_scan"]}), input("scan it"),
          mode: :stubbed,
          tool_stubs: %{"code_scan" => %{"result" => %{"summary" => "clean"}}},
          chat_model: TestModel.calling("code_scan", "all clear", %{"path" => "lib"})
        )

      # Two assistant turns: the one that asked for the tool and the one that
      # answered afterwards. An adapter that folded them into one would lose the
      # tool traffic, which is most of what a transcript is for.
      assert length(execution.interactions) == 2

      [asking, answering] = execution.interactions
      assert [%{"name" => "code_scan"}] = asking["tool_calls"]
      assert [%{"content" => content}] = asking["tool_results"]
      assert content =~ "clean"
      assert answering["response"]["content"] == "all clear"
      assert execution.final_message["content"] == "all clear"
    end

    test "the definition's prompt is the whole prompt" do
      # The difference from Sagents worth knowing about: this framework ships no
      # middleware, so nothing appends to what was published. What the model was
      # asked is what somebody reviewed.
      {:ok, chain} = LangChain.build(definition(), [])

      {:ok, execution} =
        LangChain.run(definition(), input(),
          mode: :stubbed,
          chat_model: TestModel.answering("ok")
        )

      assert chain.messages == []
      assert execution.middleware == []
    end

    test "a turn cap stops a model that will not stop" do
      # A model that answers with a tool call forever. Without a cap this is an
      # unbounded spend, and the cap is the framework's rather than ours — what
      # matters here is that `:max_turns` reaches it.
      looping = %TestModel{
        script: List.duplicate({:tool, "code_scan", %{"path" => "lib"}}, 10)
      }

      assert {:error, reason} =
               LangChain.run(definition(%{tools: ["code_scan"]}), input("loop"),
                 mode: :stubbed,
                 tool_stubs: %{"code_scan" => %{"result" => "again"}},
                 max_turns: 2,
                 chat_model: looping
               )

      assert reason =~ "max" or reason =~ "runs"
    end

    test "it reports no middleware, so a definition naming some is refused" do
      # Not a gap: "this arrangement needs a summarizer and this framework has
      # none" is a thing a reviewer should be told before it ships.
      assert LangChain.middleware_catalog() == []

      previous = Application.get_env(:atelier, :runtime)
      Application.put_env(:atelier, :runtime, LangChain)
      on_exit(fn -> Application.put_env(:atelier, :runtime, previous) end)

      assert "Summarization" in Atelier.unimplemented_middleware([%{"name" => "Summarization"}])
    end

    test "it says it cannot interrupt, so the builder never offers it" do
      refute LangChain.capabilities().interrupts
    end
  end

  describe "a model that cannot be built" do
    test "is an error about the definition, not a crash" do
      unreachable = definition(%{model: %{"provider" => "cohere", "model" => "command"}})

      assert {:error, {:no_provider, "cohere"}} = LangChain.build(unreachable, [])

      assert {:error, {:no_provider, "cohere"}} =
               LangChain.run(unreachable, input(), mode: :stubbed)
    end
  end
end
