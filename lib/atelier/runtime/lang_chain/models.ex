defmodule Atelier.Runtime.LangChain.Models do
  @moduledoc """
  A model spec becomes a LangChain chat model.

  The definition says which provider and model; `config :atelier, providers:`
  says how to reach them. Both are already in hand, so this builds the model
  rather than asking the host to — the provider-to-module mapping is LangChain
  knowledge, and this is the package that has LangChain.

  Shared by every adapter built on LangChain, `atelier_sagents` included. A
  provider table read two ways is a definition that runs against a different
  model depending on which adapter picked it up, and that is not a difference
  anybody would find quickly.

  A host that needs to construct one differently passes `:chat_model`, or
  configures its own `:runtime` and puts one there before delegating. There is
  no third mechanism, because two already cover it.

  Internal. The public API is `Atelier`.
  """

  alias Atelier.Definition
  alias Atelier.Providers

  @doc """
  The model a definition names, or the one the caller already built.

  `:chat_model` wins, for a call site that resolves models through its own
  config layers and must keep doing so. `:model` overrides the definition's
  spec, which is how one fixture runs against several models.
  """
  @spec resolve(Definition.t(), keyword()) :: {:ok, struct()} | {:error, term()}
  def resolve(%Definition{} = definition, opts) do
    case Keyword.get(opts, :chat_model) do
      nil -> for_definition(definition, opts)
      model -> {:ok, model}
    end
  end

  @doc "The model a definition's own spec names, with `:model_opts` over it."
  @spec for_definition(Definition.t(), keyword()) :: {:ok, struct()} | {:error, term()}
  def for_definition(%Definition{} = definition, opts) do
    spec = Keyword.get(opts, :model) || definition.model || %{}

    build(spec, definition, Keyword.get(opts, :model_opts, []))
  end

  @doc """
  The definition's declared fallbacks, built the way its model is.

  One that cannot be built here — a provider this node has no key for — is left
  out rather than failing the agent: a backup that is not available is not a
  reason the primary cannot run. `nil` when there are none, because that is what
  a framework reads as "no fallbacks" rather than "an empty list of them".
  """
  @spec fallbacks(Definition.t(), keyword()) :: [struct()] | nil
  def fallbacks(%Definition{} = definition, opts) do
    model_opts = Keyword.get(opts, :model_opts, [])

    definition.fallback_models
    |> List.wrap()
    |> Enum.map(&stringify/1)
    |> Enum.flat_map(fn spec ->
      case build(spec, definition, model_opts) do
        {:ok, model} -> [model]
        {:error, _reason} -> []
      end
    end)
    |> case do
      [] -> nil
      models -> models
    end
  end

  @doc """
  One model, from a spec and the provider table.

  `definition` is read for its output schema only: a definition that declares
  one is asking for structured output, and it is already stored. Making the
  caller pass it again is how a node that works in the builder comes back as
  prose in production.
  """
  @spec build(map(), Definition.t(), keyword()) :: {:ok, struct()} | {:error, term()}
  def build(spec, %Definition{} = definition, model_opts \\ []) do
    spec = stringify(spec)
    provider = Map.get(spec, "provider")
    model = Map.get(spec, "model")

    case {Providers.config(provider), model} do
      {nil, _} when is_binary(provider) -> {:error, {:no_provider, provider}}
      {nil, _} -> {:error, :no_provider}
      {_settings, nil} -> {:error, :no_model}
      {settings, model} -> construct(settings, model, spec, definition, model_opts)
    end
  end

  defp construct(settings, model, spec, definition, model_opts) do
    case Keyword.fetch(settings, :module) do
      {:ok, module} ->
        attrs = settings |> attrs(model, spec, definition, model_opts) |> ask_for_usage(module)
        apply_new(module, attrs)

      :error ->
        {:error, :no_provider_module}
    end
  end

  # Everything the definition already knows, plus what only config can say.
  # `model_opts` wins over the definition, which is how one fixture runs against
  # several models without the definition being edited.
  defp attrs(settings, model, spec, definition, model_opts) do
    settings
    |> Keyword.drop([:module, :api_key])
    |> Map.new()
    |> Map.put(:model, model)
    |> put_present(:api_key, Providers.api_key(settings))
    |> put_present(:temperature, model_opts[:temperature] || Map.get(spec, "temperature"))
    |> put_present(:stream, first_present(model_opts[:stream], Map.get(spec, "stream")))
    |> put_structured(model_opts[:json_schema] || definition.output_schema)
  end

  # An OpenAI-style provider leaves token usage out of a streamed answer unless
  # asked (`stream_options`), and usage is what a host's caps count. Asked for
  # on any model that has the option, unless config already says what it wants.
  defp ask_for_usage(%{stream: true} = attrs, module) do
    if Map.has_key?(attrs, :stream_options) or not has_field?(module, :stream_options),
      do: attrs,
      else: Map.put(attrs, :stream_options, %{include_usage: true})
  end

  defp ask_for_usage(attrs, _module), do: attrs

  defp has_field?(module, field),
    do:
      Code.ensure_loaded?(module) and function_exported?(module, :__struct__, 0) and
        Map.has_key?(module.__struct__(), field)

  defp put_structured(attrs, nil), do: attrs

  defp put_structured(attrs, schema),
    do: attrs |> Map.put(:json_response, true) |> Map.put(:json_schema, schema)

  # `||` would lose an explicit `false`, and "do not stream" is a real answer.
  defp first_present(nil, fallback), do: fallback
  defp first_present(value, _fallback), do: value

  defp put_present(attrs, _key, nil), do: attrs
  defp put_present(attrs, _key, ""), do: attrs
  defp put_present(attrs, key, value), do: Map.put(attrs, key, value)

  # `new/1` where a chat model offers it, `new!/1` where it does not. A provider
  # module that raises on bad attrs should not take the run with it: "this model
  # could not be built" is a result, not an exception.
  defp apply_new(module, attrs) do
    cond do
      Code.ensure_loaded?(module) and function_exported?(module, :new, 1) ->
        module.new(attrs)

      Code.ensure_loaded?(module) and function_exported?(module, :new!, 1) ->
        {:ok, module.new!(attrs)}

      true ->
        {:error, {:unusable_provider_module, module}}
    end
  rescue
    error -> {:error, Exception.message(error)}
  end

  defp stringify(map) when is_map(map), do: Map.new(map, fn {k, v} -> {to_string(k), v} end)
  defp stringify(other), do: other
end
