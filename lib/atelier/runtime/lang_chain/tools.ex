defmodule Atelier.Runtime.LangChain.Tools do
  @moduledoc """
  A definition's tool names become LangChain functions.

  Schemas from the catalog, behaviour from the host. A named tool with no
  contract or no implementation is dropped rather than sent as a hole:
  publishing already refuses that definition, and a run may be more forgiving
  than a publish.

  Shared by every adapter built on LangChain. What a tool *is* — a name, a
  schema, an implementation — is the library's; what it becomes is this
  framework's, and two adapters binding it differently would mean a stubbed run
  that proves nothing about the real one.

  ## The three modes, and the one that matters

  `:integration` binds each tool to its implementation. `:stubbed` and
  `:replay` never reach one: they answer from the case's stubs, or say plainly
  that there was no stub. That is the whole safety story — a stubbed run cannot
  execute a tool even if somebody wires it wrong, because the function it was
  given does not know how.

  Internal. The public API is `Atelier`.
  """

  alias Atelier.Config
  alias Atelier.Definition
  alias Atelier.Tools.Implementations, as: Tools
  alias Atelier.Tools.Modules
  alias LangChain.Function

  @doc """
  The functions a definition's tools become.

  `:mode` decides whether they execute — `:integration` unless told otherwise,
  because `run/3` always says which mode it wants, so the default is met only by
  a host building an agent for production, and production runs real tools.
  `:tool_stubs` is what the other modes answer from.
  """
  @spec for_definition(Definition.t(), keyword()) :: [struct()]
  def for_definition(%Definition{} = definition, opts \\ []) do
    stubs = Keyword.get(opts, :tool_stubs, %{})
    mode = Keyword.get(opts, :mode, :integration)

    # The catalog is read through the store — the database where there is one,
    # the runner API from a sandbox — in one request for every tool named.
    definition.tools
    |> List.wrap()
    |> Tools.contracts()
    |> Enum.map(fn contract -> function(contract.name, contract, mode, stubs) end)
  end

  @doc """
  Tools a caller handed over, converted where they are neutral.

  The assistant passes `Atelier.Tools.Spec` for a surface's actions — a shape
  that names no framework, so turning it into this one's is the adapter's job.
  Anything else is assumed to be in that type already. `nil` when the caller
  passed none, which is how a caller says "use the definition's".
  """
  @spec given(keyword()) :: [struct()] | nil
  def given(opts) do
    case Keyword.get(opts, :tools) do
      nil -> nil
      tools -> Enum.map(tools, &from_spec/1)
    end
  end

  @doc """
  Tool definitions with **unreachable** implementations, for replay.

  Replay calls the chat model directly rather than running a chain, so no tool
  is ever executed — a tool call in the response comes back as a struct to look
  at. The stub exists to satisfy the struct's validation and cannot be reached
  by construction, because a request that could carry executable code would make
  the guarantee depend on nobody making a mistake.
  """
  @spec unreachable([map()]) :: [struct()]
  def unreachable(tools) when is_list(tools) do
    Enum.map(tools, fn tool ->
      Function.new!(%{
        name: tool["name"],
        description: tool["description"],
        parameters_schema: tool["parameters_schema"] || tool["input_schema"],
        function: fn _args, _context -> {:ok, ""} end
      })
    end)
  end

  def unreachable(_tools), do: []

  defp from_spec(%Atelier.Tools.Spec{} = spec) do
    Function.new!(%{
      name: spec.name,
      description: spec.description,
      parameters_schema: spec.schema,
      function: spec.run
    })
  end

  defp from_spec(other), do: other

  # An implementation that exports `build/1` shapes its own function; the rest
  # get one wrapped around `run/2`, with the contract's required arguments
  # checked before the code sees them.
  defp function(name, contract, :integration, _stubs) do
    module = Tools.implementation(name)

    if Config.exports?(module, :build, 1) do
      module.build(%{
        "name" => name,
        "description" => contract.description,
        "input_schema" => contract.input_schema
      })
    else
      Function.new!(%{
        name: name,
        description: contract.description || "",
        parameters_schema: contract.input_schema,
        function: fn args, context ->
          case Modules.check_args(args, contract.input_schema) do
            :ok -> Tools.invoke(name, args, context)
            {:error, message} -> {:error, message}
          end
        end
      })
    end
  end

  defp function(name, contract, mode, stubs) do
    Function.new!(%{
      name: name,
      description: contract.description || "",
      parameters_schema: contract.input_schema,
      function: fn args, context -> invoke(name, args, context, mode, stubs) end
    })
  end

  # The whole safety story in one function: outside `:integration` nothing runs
  # the real thing, and a missing stub says so rather than answering emptily.
  defp invoke(name, _args, _context, _mode, stubs) do
    case Map.get(stubs, name) || Map.get(stubs, to_string(name)) do
      nil ->
        {:error,
         "no stub for #{name}. This run does not execute tools; add a stub to the case " <>
           "to say what it returns."}

      %{"result" => result} ->
        {:ok, result}

      %{"error" => message} ->
        {:error, message}

      result ->
        {:ok, result}
    end
  end
end
