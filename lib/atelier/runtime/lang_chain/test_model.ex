defmodule Atelier.Runtime.LangChain.TestModel do
  @moduledoc """
  A chat model that answers without a provider.

  What `Atelier.Test.RuntimeConformance` needs and cannot build: a model is a
  framework's struct, so the suite asks the adapter for one. This is the
  LangChain answer, and it serves `atelier_sagents` too — Sagents runs a
  LangChain chain underneath, so a fake LangChain model is a fake Sagents model.

  It implements the one function a chat model is called through, which is also
  the narrowest possible statement of what this library needs from a provider:
  given messages and tools, answer.

  It ships, because the suite that needs it is in another package now:
  `atelier_sagents` runs the same conformance suite and a Sagents agent is a
  LangChain chain underneath, so a fake LangChain model is the fake model both
  adapters want. A second copy would be a second thing to keep in step.

  Test support. Nothing in application code should name it.
  """

  use Ecto.Schema

  alias LangChain.Message
  alias LangChain.Message.ToolCall

  @primary_key false
  embedded_schema do
    # What to answer, in order. Each element is either a string — answer this and
    # stop — or `{:tool, name, arguments}`, meaning ask for that tool first.
    field(:script, {:array, :any}, virtual: true, default: [])
    field(:model, :string, default: "test-model")
    field(:temperature, :float)
    field(:stream, :boolean, default: false)
    field(:json_response, :boolean)
    field(:json_schema, :map)
    field(:endpoint, :string)
    field(:callbacks, {:array, :map}, default: [])
  end

  @doc "A model that answers `text` and stops."
  @spec answering(String.t()) :: t()
  def answering(text), do: %__MODULE__{script: [text]}

  @doc """
  A model that asks for `tool` once with `arguments`, then answers `text`.

  The arguments matter: LangChain checks a tool call against the schema before it
  invokes anything, so a call missing a required parameter never reaches the
  implementation — or the stub standing in for it.
  """
  @spec calling(String.t(), String.t(), map()) :: t()
  def calling(tool, text, arguments \\ %{}),
    do: %__MODULE__{script: [{:tool, tool, arguments}, text]}

  @doc """
  Answer the next step of the script.

  Which step depends on what is already in `messages`: a chain calls this again
  after a tool has answered, and the tool result is how it knows. Counting the
  assistant turns already taken is what makes the same struct usable across a
  multi-turn run without the model holding state.
  """
  @spec call(t(), [struct()] | String.t(), [struct()]) :: {:ok, struct()} | {:error, term()}
  def call(%__MODULE__{} = model, messages, _tools \\ []) do
    taken = messages |> List.wrap() |> Enum.count(&(&1.role == :assistant))

    case Enum.at(model.script, taken) do
      nil -> {:ok, Message.new_assistant!(%{content: ""})}
      {:tool, name, arguments} -> {:ok, tool_call(name, arguments)}
      text -> {:ok, answer(model, text)}
    end
  end

  @doc """
  A model that answers `text` and stops, **streaming** it: each word arrives as
  a delta through the model's callbacks before the whole message is returned —
  what a provider asked to stream does.
  """
  @spec streaming(String.t()) :: t()
  def streaming(text), do: %__MODULE__{script: [text], stream: true}

  # A streaming model fires its deltas, then answers with the whole message, the
  # way a provider's model does once its stream has been merged.
  defp answer(%__MODULE__{stream: true, callbacks: callbacks}, text) do
    text
    |> String.split(~r/(?<= )/)
    |> Enum.each(fn chunk ->
      delta =
        LangChain.MessageDelta.new!(%{content: chunk, role: :assistant, status: :incomplete})

      LangChain.Callbacks.fire(callbacks, :on_llm_new_delta, [[delta]])
    end)

    Message.new_assistant!(%{content: text})
  end

  defp answer(_model, text), do: Message.new_assistant!(%{content: text})

  @doc """
  Whether a failure is worth falling back for. Never, here.

  A chat model is asked this when a run has fallbacks, so a model that does not
  answer it cannot be used in one — which is how this was found.
  """
  @spec retry_on_fallback?(term()) :: boolean()
  def retry_on_fallback?(_reason), do: false

  defp tool_call(name, arguments) do
    Message.new_assistant!(%{
      content: nil,
      tool_calls: [
        ToolCall.new!(%{
          call_id: "call_#{name}",
          name: name,
          arguments: arguments,
          status: :complete
        })
      ]
    })
  end

  @type t :: %__MODULE__{}
end
