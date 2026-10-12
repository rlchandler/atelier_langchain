defmodule Atelier.Runtime.LangChain.ModelsTest do
  @moduledoc """
  What a model spec becomes, where that is this package's choice rather than
  LangChain's.
  """

  use ExUnit.Case, async: false

  alias Atelier.Definition
  alias Atelier.Runtime.LangChain.Models

  setup do
    System.put_env("ATELIER_TEST_GROK_KEY", "models-test")
    System.put_env("ATELIER_TEST_ANTHROPIC_KEY", "models-test")

    on_exit(fn ->
      System.delete_env("ATELIER_TEST_GROK_KEY")
      System.delete_env("ATELIER_TEST_ANTHROPIC_KEY")
    end)
  end

  defp build(spec, model_opts),
    do: Models.build(spec, Definition.new!(%{agent_key: "models"}), model_opts)

  @grok %{"provider" => "grok", "model" => "grok-4.3"}

  describe "a streamed answer's token usage" do
    test "is asked for from a provider that leaves it out unless asked" do
      assert {:ok, model} = build(@grok, stream: true)
      assert model.stream_options == %{include_usage: true}
    end

    test "is not asked for when the answer is not streamed" do
      assert {:ok, model} = build(@grok, stream: false)
      assert model.stream_options == nil
    end

    test "is left to a model with no such option" do
      assert {:ok, model} =
               build(%{"provider" => "anthropic", "model" => "claude-haiku-4-5"}, stream: true)

      refute Map.has_key?(model, :stream_options)
    end
  end
end
